//! 19-layer Temporal Codebook MTP and FeedbackRouter GPU execution helpers for Talker.

use rand::{Rng, rngs::StdRng};
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{InferArgmaxParams, InferCausalAttnParams, InferSampleTopKParams, MlaRopeLayout};

use super::{
    cache::{KvLayerPool, TalkerCache, TalkerScratch},
    engine::{TalkerEngine, write_u32_buf, write_u32_buf_at},
    sampling::{TalkerSamplingConfig, make_talker_rng, read_bf16_as_f32, sample_topk},
};
use crate::{
    error::Result,
    ops::Llada3Ops,
    talker_weights::{MtpLayerWeights, TalkerWeights},
};

impl<B: Backend> TalkerEngine<B> {
    /// Encodes all 19 Temporal MTP layers, GPU-side greedy argmax or Top-K stochastic sampling,
    /// and FeedbackRouter directly into an active `batch` (expects `mtp_code_ids[0]` to already
    /// hold `codec0` on GPU).
    pub(super) fn encode_mtp_and_feedback_in_batch(
        &self,
        batch: &mut B::Batch,
        sampling: &TalkerSamplingConfig,
        rng: &mut StdRng,
        cache: &TalkerCache<B>,
    ) -> Result<()> {
        let tc = &self.weights.cfg.talker_config;
        let mc = &self.weights.cfg.mtp_config;
        let n_res = mc.num_codebooks - 1;
        let m_pos = cache.mtp_kv_len;
        let greedy = sampling.temperature <= 0.0;
        let inv_t = if greedy {
            0.0
        } else {
            1.0 / sampling.temperature
        };
        let argmax_blocks = 32u32.min((mc.vocab_size as u32).div_ceil(256)).max(1);

        self.ops.linear_weight(
            batch,
            &self.weights.mtp_hidden_proj,
            self.scratch.final_hidden.slice(0, tc.hidden_size * 2)?,
            self.scratch.mtp_h.slice(0, mc.dim * 2)?,
            1,
        )?;
        self.ops.linear_weight(
            batch,
            &self.weights.mtp_detail_proj,
            cache.detail_buf.view(),
            self.scratch.mtp_extra.slice(0, mc.dim * 2)?,
            1,
        )?;
        batch.barrier()?;

        let mut kv_idx = 0usize;
        for (j, layer) in self.weights.mtp_shared.iter().enumerate() {
            Self::encode_mtp_layer(
                &self.ops,
                mc,
                layer,
                &self.scratch,
                batch,
                Some(self.scratch.mtp_code_ids.slice(0, 4)?),
                j == 0,
                m_pos,
                1,
                &cache.mtp_kv[kv_idx],
            )?;
            kv_idx += 1;
        }

        for (k, (layer, head)) in self
            .weights
            .mtp_residual
            .iter()
            .zip(self.weights.mtp_heads.iter())
            .enumerate()
        {
            Self::encode_mtp_layer(
                &self.ops,
                mc,
                layer,
                &self.scratch,
                batch,
                Some(self.scratch.mtp_code_ids.slice(k * 4, 4)?),
                false,
                m_pos,
                1,
                &cache.mtp_kv[kv_idx],
            )?;
            kv_idx += 1;

            let head_in_view = if mc.residual_stream
                && let Some(ref fn_w) = layer.final_norm
            {
                self.ops.rmsnorm_bf16(
                    batch,
                    self.scratch.mtp_h.slice(0, mc.dim * 2)?,
                    fn_w.view(),
                    self.scratch.mtp_head_in.view(),
                    1,
                    mc.dim,
                    mc.norm_eps,
                )?;
                batch.barrier()?;
                self.scratch.mtp_head_in.view()
            } else {
                self.scratch.mtp_h.slice(0, mc.dim * 2)?
            };

            self.ops
                .linear_weight(batch, head, head_in_view, self.scratch.mtp_logits.view(), 1)?;
            batch.barrier()?;
            if greedy {
                self.ops.infer.argmax_two_stage(
                    batch,
                    self.scratch.mtp_logits.view(),
                    self.scratch.argmax_vals.view(),
                    self.scratch.argmax_idxs.view(),
                    self.scratch.mtp_code_ids.slice((k + 1) * 4, 4)?,
                    InferArgmaxParams {
                        m: 1,
                        n: mc.vocab_size as u32,
                        num_blocks: argmax_blocks,
                    },
                )?;
            } else {
                let seed: u64 = rng.random();
                self.ops.infer.sample_topk(
                    batch,
                    self.scratch.mtp_logits.view(),
                    self.scratch.mtp_code_ids.slice((k + 1) * 4, 4)?,
                    InferSampleTopKParams {
                        n: mc.vocab_size as u32,
                        top_k: sampling.mtp_top_k.min(mc.vocab_size) as u32,
                        inv_temperature: inv_t,
                        seed_lo: seed as u32,
                        seed_hi: (seed >> 32) as u32,
                        pad0: 0,
                    },
                )?;
            }
            batch.barrier()?;
        }

        Self::encode_feedback_router(&self.ops, &self.weights, &self.scratch, batch, n_res, cache)
    }

    /// Runs the entire 19-layer Temporal MTP + GPU argmax + FeedbackRouter in ONE CommandList.
    pub(super) fn run_mtp_greedy_single_batch(
        &mut self,
        codec0: u32,
        cache: &mut TalkerCache<B>,
    ) -> Result<Vec<u32>> {
        let mc = &self.weights.cfg.mtp_config;
        write_u32_buf(&mut self.scratch.mtp_code_ids, &[codec0])?;
        let mut batch = self.dev.begin_batch()?;
        let mut dummy_rng = make_talker_rng(0);
        let greedy_cfg = TalkerSamplingConfig {
            temperature: 0.0,
            ..TalkerSamplingConfig::default()
        };
        self.encode_mtp_and_feedback_in_batch(&mut batch, &greedy_cfg, &mut dummy_rng, cache)?;
        batch.commit_and_wait()?;

        let mut raw = vec![0u8; mc.num_codebooks * 4];
        self.dev
            .read_device_bytes_at(&self.scratch.mtp_code_ids, 0, &mut raw)?;
        let codes = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        Ok(codes)
    }

    /// Runs all 19 Temporal MTP layers + GPU-side Top-K stochastic sampling + FeedbackRouter
    /// inside ONE single CommandList (eliminates 15 per-codebook host sync roundtrips per frame).
    pub(super) fn run_mtp_sampled(
        &mut self,
        codec0: u32,
        sampling: &TalkerSamplingConfig,
        rng: &mut StdRng,
        cache: &mut TalkerCache<B>,
    ) -> Result<Vec<u32>> {
        let tc = &self.weights.cfg.talker_config;
        let mc = &self.weights.cfg.mtp_config;
        let n_res = mc.num_codebooks - 1;
        let m_pos = cache.mtp_kv_len;

        // Fast zero-sync single-CommandList GPU path when vocab <= 4096 and top_k in 1..=64
        if mc.vocab_size <= 4096 && sampling.mtp_top_k > 0 && sampling.mtp_top_k <= 64 {
            write_u32_buf(&mut self.scratch.mtp_code_ids, &[codec0])?;
            let mut batch = self.dev.begin_batch()?;
            self.encode_mtp_and_feedback_in_batch(&mut batch, sampling, rng, cache)?;
            batch.commit_and_wait()?;

            let mut raw = vec![0u8; mc.num_codebooks * 4];
            self.dev
                .read_device_bytes_at(&self.scratch.mtp_code_ids, 0, &mut raw)?;
            let codes = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            return Ok(codes);
        }

        // Fallback host-sampled path for out-of-range vocab_size or top_k > 64
        let mut codes = Vec::with_capacity(mc.num_codebooks);
        codes.push(codec0);
        write_u32_buf(&mut self.scratch.mtp_code_ids, &[codec0])?;

        // Run projections + 4 shared layers in 1 CommandList
        {
            let mut batch = self.dev.begin_batch()?;
            self.ops.linear_weight(
                &mut batch,
                &self.weights.mtp_hidden_proj,
                self.scratch.final_hidden.slice(0, tc.hidden_size * 2)?,
                self.scratch.mtp_h.slice(0, mc.dim * 2)?,
                1,
            )?;
            self.ops.linear_weight(
                &mut batch,
                &self.weights.mtp_detail_proj,
                cache.detail_buf.view(),
                self.scratch.mtp_extra.slice(0, mc.dim * 2)?,
                1,
            )?;
            batch.barrier()?;
            for (j, layer) in self.weights.mtp_shared.iter().enumerate() {
                Self::encode_mtp_layer(
                    &self.ops,
                    mc,
                    layer,
                    &self.scratch,
                    &mut batch,
                    Some(self.scratch.mtp_code_ids.slice(0, 4)?),
                    j == 0,
                    m_pos,
                    1,
                    &cache.mtp_kv[j],
                )?;
            }
            batch.commit_and_wait()?;
        }

        // Run each residual codebook layer + top-k sample
        for (k, (layer, head)) in self
            .weights
            .mtp_residual
            .iter()
            .zip(self.weights.mtp_heads.iter())
            .enumerate()
        {
            let prev_id = *codes.last().unwrap_or(&codec0);
            write_u32_buf_at(&mut self.scratch.mtp_code_ids, k * 4, &[prev_id])?;
            {
                let mut batch = self.dev.begin_batch()?;
                Self::encode_mtp_layer(
                    &self.ops,
                    mc,
                    layer,
                    &self.scratch,
                    &mut batch,
                    Some(self.scratch.mtp_code_ids.slice(k * 4, 4)?),
                    false,
                    m_pos,
                    1,
                    &cache.mtp_kv[mc.shared_layers + k],
                )?;
                let head_in_view = if mc.residual_stream
                    && let Some(ref fn_w) = layer.final_norm
                {
                    self.ops.rmsnorm_bf16(
                        &mut batch,
                        self.scratch.mtp_h.slice(0, mc.dim * 2)?,
                        fn_w.view(),
                        self.scratch.mtp_head_in.view(),
                        1,
                        mc.dim,
                        mc.norm_eps,
                    )?;
                    batch.barrier()?;
                    self.scratch.mtp_head_in.view()
                } else {
                    self.scratch.mtp_h.slice(0, mc.dim * 2)?
                };
                self.ops.linear_weight(
                    &mut batch,
                    head,
                    head_in_view,
                    self.scratch.mtp_logits.view(),
                    1,
                )?;
                batch.commit_and_wait()?;
            }
            let logits_f32 =
                read_bf16_as_f32(self.dev.as_ref(), &self.scratch.mtp_logits, mc.vocab_size)?;
            let chosen = sample_topk(&logits_f32, sampling.temperature, sampling.mtp_top_k, rng);
            codes.push(chosen);
        }

        // Write all sampled codes and update FeedbackRouter in 1 CommandList
        write_u32_buf(&mut self.scratch.mtp_code_ids, &codes)?;
        {
            let mut batch = self.dev.begin_batch()?;
            Self::encode_feedback_router(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                n_res,
                cache,
            )?;
            batch.commit_and_wait()?;
        }

        Ok(codes)
    }

    pub(super) fn encode_mtp_prefill(
        ops: &Llada3Ops<B>,
        w: &TalkerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        seq_len: usize,
        cache: &TalkerCache<B>,
    ) -> Result<()> {
        let tc = &w.cfg.talker_config;
        let mc = &w.cfg.mtp_config;
        ops.linear_weight(
            batch,
            &w.mtp_hidden_proj,
            s.final_hidden.slice(0, seq_len * tc.hidden_size * 2)?,
            s.mtp_h.slice(0, seq_len * mc.dim * 2)?,
            seq_len,
        )?;
        ops.infer.copy(
            batch,
            s.mtp_zero.slice(0, seq_len * mc.dim * 2)?,
            s.mtp_extra.slice(0, seq_len * mc.dim * 2)?,
            (seq_len * mc.dim) as u32,
        )?;
        batch.barrier()?;

        let mut kv_idx = 0usize;
        for (i, layer) in w.mtp_shared.iter().enumerate() {
            Self::encode_mtp_layer(
                ops,
                mc,
                layer,
                s,
                batch,
                None,
                i == 0,
                0,
                seq_len,
                &cache.mtp_kv[kv_idx],
            )?;
            kv_idx += 1;
        }
        for layer in &w.mtp_residual {
            Self::encode_mtp_layer(
                ops,
                mc,
                layer,
                s,
                batch,
                None,
                false,
                0,
                seq_len,
                &cache.mtp_kv[kv_idx],
            )?;
            kv_idx += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_layer(
        ops: &Llada3Ops<B>,
        mc: &crate::config::TemporalMtpConfig,
        layer: &MtpLayerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        code_ids_view: Option<B::View<'_>>,
        add_extra: bool,
        start_pos: usize,
        seq_len: usize,
        layer_kv: &KvLayerPool<B>,
    ) -> Result<()> {
        let dim = mc.dim;
        let q_w = mc.num_heads * mc.head_dim;
        let kv_w = mc.num_kv_heads * mc.head_dim;
        let qkvg_w = q_w + 2 * kv_w + if mc.attention_gate { q_w } else { 0 };
        let scale = 1.0 / (mc.head_dim as f32).sqrt();

        // 1. Code embedding + optional extra detail
        if let Some(ids) = code_ids_view {
            ops.embed_bf16(
                batch,
                ids,
                layer.embedding.view(),
                s.mtp_e.slice(0, seq_len * dim * 2)?,
                seq_len,
                dim,
                mc.vocab_size,
            )?;
        } else {
            ops.infer.copy(
                batch,
                s.mtp_zero.slice(0, seq_len * dim * 2)?,
                s.mtp_e.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
        }
        batch.barrier()?;
        if add_extra {
            ops.infer.residual_add(
                batch,
                s.mtp_e.slice(0, seq_len * dim * 2)?,
                s.mtp_extra.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
            batch.barrier()?;
        }

        // 2. Merge(concat(e_norm(e), h_norm(h)))
        for t in 0..seq_len {
            let row_off = t * dim * 2;
            let merge_off = t * 2 * dim * 2;
            ops.rmsnorm_bf16(
                batch,
                s.mtp_e.slice(row_off, dim * 2)?,
                layer.e_norm.view(),
                s.mtp_merge_in.slice(merge_off, dim * 2)?,
                1,
                dim,
                mc.norm_eps,
            )?;
            ops.rmsnorm_bf16(
                batch,
                s.mtp_h.slice(row_off, dim * 2)?,
                layer.h_norm.view(),
                s.mtp_merge_in.slice(merge_off + dim * 2, dim * 2)?,
                1,
                dim,
                mc.norm_eps,
            )?;
        }
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &layer.merge,
            s.mtp_merge_in.slice(0, seq_len * 2 * dim * 2)?,
            s.mtp_merged.slice(0, seq_len * dim * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        if mc.residual_stream {
            ops.infer.residual_add(
                batch,
                s.mtp_h.slice(0, seq_len * dim * 2)?,
                s.mtp_merged.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
        } else {
            ops.infer.copy(
                batch,
                s.mtp_merged.slice(0, seq_len * dim * 2)?,
                s.mtp_h.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
        }
        batch.barrier()?;

        // 3. Temporal Attention (qkvg + QK-Norm + interleaved RoPE + GQA + sigmoid gate)
        ops.rmsnorm_bf16(
            batch,
            s.mtp_h.slice(0, seq_len * dim * 2)?,
            layer.attn_norm.view(),
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            seq_len,
            dim,
            mc.norm_eps,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &layer.qkvg,
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            s.mtp_qkvg.slice(0, seq_len * qkvg_w * 2)?,
            seq_len,
        )?;
        batch.barrier()?;

        for t in 0..seq_len {
            let row_b = t * qkvg_w * 2;
            ops.rmsnorm_bf16(
                batch,
                s.mtp_qkvg.slice(row_b, q_w * 2)?,
                layer.q_norm.view(),
                s.mtp_q_norm.slice(t * q_w * 2, q_w * 2)?,
                mc.num_heads,
                mc.head_dim,
                mc.norm_eps,
            )?;
            ops.rmsnorm_bf16(
                batch,
                s.mtp_qkvg.slice(row_b + q_w * 2, kv_w * 2)?,
                layer.k_norm.view(),
                s.mtp_k_norm.slice(t * kv_w * 2, kv_w * 2)?,
                mc.num_kv_heads,
                mc.head_dim,
                mc.norm_eps,
            )?;
            ops.infer.copy(
                batch,
                s.mtp_qkvg.slice(row_b + (q_w + kv_w) * 2, kv_w * 2)?,
                layer_kv
                    .v_pool
                    .slice((start_pos + t) * kv_w * 2, kv_w * 2)?,
                kv_w as u32,
            )?;
            if mc.attention_gate {
                ops.infer.copy(
                    batch,
                    s.mtp_qkvg.slice(row_b + (q_w + 2 * kv_w) * 2, q_w * 2)?,
                    s.mtp_gate.slice(t * q_w * 2, q_w * 2)?,
                    q_w as u32,
                )?;
            }
        }
        batch.barrier()?;

        ops.mla.rope_bf16(
            batch,
            s.mtp_q_norm.slice(0, seq_len * q_w * 2)?,
            s.mtp_q_rot.slice(0, seq_len * q_w * 2)?,
            seq_len,
            mc.num_heads,
            mc.head_dim,
            start_pos,
            MlaRopeLayout::InterleavedToInterleaved,
            mc.rope_theta,
        )?;
        ops.mla.rope_bf16(
            batch,
            s.mtp_k_norm.slice(0, seq_len * kv_w * 2)?,
            layer_kv
                .k_pool
                .slice(start_pos * kv_w * 2, seq_len * kv_w * 2)?,
            seq_len,
            mc.num_kv_heads,
            mc.head_dim,
            start_pos,
            MlaRopeLayout::InterleavedToInterleaved,
            mc.rope_theta,
        )?;
        batch.barrier()?;

        ops.infer.causal_gqa_attn(
            batch,
            s.mtp_q_rot.slice(0, seq_len * q_w * 2)?,
            layer_kv.k_pool.view(),
            layer_kv.v_pool.view(),
            s.mtp_attn_out.slice(0, seq_len * q_w * 2)?,
            InferCausalAttnParams {
                m: seq_len as u32,
                start_pos: start_pos as u32,
                n_heads: mc.num_heads as u32,
                n_kv: mc.num_kv_heads as u32,
                head_dim: mc.head_dim as u32,
                scale,
            },
        )?;
        batch.barrier()?;

        if mc.attention_gate {
            ops.mla.head_gate_bf16(
                batch,
                s.mtp_attn_out.slice(0, seq_len * q_w * 2)?,
                s.mtp_gate.slice(0, seq_len * q_w * 2)?,
                seq_len,
                q_w,
                1,
            )?;
            batch.barrier()?;
        }

        ops.linear_weight(
            batch,
            &layer.out_proj,
            s.mtp_attn_out.slice(0, seq_len * q_w * 2)?,
            s.mtp_proj_out.slice(0, seq_len * dim * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        ops.infer.residual_add(
            batch,
            s.mtp_h.slice(0, seq_len * dim * 2)?,
            s.mtp_proj_out.slice(0, seq_len * dim * 2)?,
            (seq_len * dim) as u32,
        )?;
        batch.barrier()?;

        // 4. SwiGLU FFN
        ops.rmsnorm_bf16(
            batch,
            s.mtp_h.slice(0, seq_len * dim * 2)?,
            layer.ffn_norm.view(),
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            seq_len,
            dim,
            mc.norm_eps,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &layer.gate,
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            s.mtp_ffn_gate
                .slice(0, seq_len * mc.intermediate_size * 2)?,
            seq_len,
        )?;
        ops.linear_weight(
            batch,
            &layer.up,
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            s.mtp_ffn_up.slice(0, seq_len * mc.intermediate_size * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        ops.swiglu_bf16(
            batch,
            s.mtp_ffn_gate
                .slice(0, seq_len * mc.intermediate_size * 2)?,
            s.mtp_ffn_up.slice(0, seq_len * mc.intermediate_size * 2)?,
            s.mtp_ffn_mid.slice(0, seq_len * mc.intermediate_size * 2)?,
            seq_len * mc.intermediate_size,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &layer.down,
            s.mtp_ffn_mid.slice(0, seq_len * mc.intermediate_size * 2)?,
            s.mtp_proj_out.slice(0, seq_len * dim * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        ops.infer.residual_add(
            batch,
            s.mtp_h.slice(0, seq_len * dim * 2)?,
            s.mtp_proj_out.slice(0, seq_len * dim * 2)?,
            (seq_len * dim) as u32,
        )?;
        batch.barrier()?;

        if !mc.residual_stream
            && let Some(ref fn_w) = layer.final_norm
        {
            ops.rmsnorm_bf16(
                batch,
                s.mtp_h.slice(0, seq_len * dim * 2)?,
                fn_w.view(),
                s.mtp_norm.slice(0, seq_len * dim * 2)?,
                seq_len,
                dim,
                mc.norm_eps,
            )?;
            batch.barrier()?;
            ops.infer.copy(
                batch,
                s.mtp_norm.slice(0, seq_len * dim * 2)?,
                s.mtp_h.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
            batch.barrier()?;
        }

        Ok(())
    }

    fn encode_feedback_router(
        ops: &Llada3Ops<B>,
        w: &TalkerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        n_res: usize,
        cache: &TalkerCache<B>,
    ) -> Result<()> {
        let tc = &w.cfg.talker_config;
        let mc = &w.cfg.mtp_config;
        let h = tc.hidden_size;

        // next_fb = codec_embedding[codec0]
        ops.embed_bf16(
            batch,
            s.mtp_code_ids.slice(0, 4)?,
            w.codec_embedding.view(),
            s.next_fb.view(),
            1,
            h,
            tc.vocab_size,
        )?;
        ops.infer.copy(
            batch,
            s.mtp_zero.slice(0, h * 2)?,
            s.next_detail.view(),
            h as u32,
        )?;
        batch.barrier()?;

        for k in 0..n_res {
            let codebook_idx = k + 1;
            ops.embed_bf16(
                batch,
                s.mtp_code_ids.slice(codebook_idx * 4, 4)?,
                w.feedback_embeddings[k].view(),
                s.fb_tmp.view(),
                1,
                h,
                mc.vocab_size,
            )?;
            batch.barrier()?;
            if codebook_idx < w.cfg.feedback_codebooks {
                ops.infer
                    .residual_add(batch, s.next_fb.view(), s.fb_tmp.view(), h as u32)?;
            } else {
                ops.infer
                    .residual_add(batch, s.next_detail.view(), s.fb_tmp.view(), h as u32)?;
            }
            batch.barrier()?;
        }

        ops.infer
            .copy(batch, s.next_fb.view(), cache.feedback_buf.view(), h as u32)?;
        ops.infer.copy(
            batch,
            s.next_detail.view(),
            cache.detail_buf.view(),
            h as u32,
        )?;
        batch.barrier()?;
        Ok(())
    }
}
