use tensa_qwen4_backend::{
    Backend, BatchedMtpSampleParams, CommandList, DeviceBuffer, DeviceView, EmbedParams,
    HcNormParams, IndexerParams, MTP_SPARSE_DIST_M, QsaParams, QuantWeight, Qwen4Kernels,
};

use super::head::MtpHead;
use crate::engine::{
    cache::{LayerCache, Scratch},
    config::TextConfig,
    error::Result,
    model::{Mixer, PendingInject, encode_hc_block, encode_moe_block},
};

impl<B: Backend> MtpHead<B> {
    /// Encodes one pointer-table batched Lightning MTP step across `s` independent sequences:
    /// - `out_draft_toks == None`: **prime-only mode** (advances `mtp_qsa_slots` KV caches and
    ///   stops before MoE / `final_hc` / `draft_lm_head`, taking `< 0.08 ms`).
    /// - `out_draft_toks == Some(dst)`: **batched draft mode** (runs 1-layer QSA + Marlin MoE +
    ///   `final_hc` + shortlist `draft_lm_head` + GPU argmax across all `s` sequences in ONE
    ///   command list -> `~0.45 ms`!).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batched_step(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_qsa_slots: B::View<'_>,
        scratch: &Scratch<B>,
        out_draft_toks: Option<B::View<'_>>,
        out_h: Option<B::View<'_>>,
    ) -> Result<()> {
        self.encode_batched_step_sampled(
            batch,
            pipes,
            tc,
            embed,
            hidden_in,
            next_token_ids,
            s,
            mtp_qsa_slots,
            scratch,
            out_draft_toks,
            out_h,
            None,
        )
    }

    /// Batched MTP step supporting both greedy (`stochastic_draft = None`) and per-slot stochastic
    /// drafting emitting sparse truncated distributions `Q_s` (`clade:RFC-129` M2).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batched_step_sampled(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_qsa_slots: B::View<'_>,
        scratch: &Scratch<B>,
        out_draft_toks: Option<B::View<'_>>,
        out_h: Option<B::View<'_>>,
        stochastic_draft: Option<(B::View<'_>, B::View<'_>, u32)>,
    ) -> Result<()> {
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let a = &scratch.arena;

        let emb_v = a.view(scratch.mtp_emb)?;
        let emb_norm_v = a.view(scratch.mtp_emb_norm)?;
        let proj_emb_v = a.view(scratch.mtp_proj_emb)?;
        let hid_norm_v = a.view(scratch.mtp_hid_norm)?;
        let proj_hid_v = a.view(scratch.mtp_proj_hid)?;
        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let block_out_v = a.view(scratch.block_out)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let logits_v = a.view(scratch.logits)?;

        // 1. Concurrent: [embed_tile || pre_fc_norm_hidden]
        pipes.embedding_tile(
            batch,
            next_token_ids,
            embed.w_q.view(),
            embed.scales.view(),
            embed.biases.view(),
            emb_v,
            EmbedParams {
                s,
                d,
                hc: 1,
                bits: embed.bits,
                g: embed.group_size,
            },
        )?;
        pipes.rms_norm_full(
            batch,
            hidden_in,
            self.pre_fc_norm_hidden.view(),
            hid_norm_v,
            s,
            hc * d,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        // 2. Concurrent: [pre_fc_norm_embedding || fc_hidden]
        pipes.rms_norm_full(
            batch,
            emb_v,
            self.pre_fc_norm_embedding.view(),
            emb_norm_v,
            s,
            d,
            tc.rms_norm_eps,
        )?;
        self.fc_hidden
            .encode_matmul(pipes, batch, hid_norm_v, proj_hid_v, s * hc)?;
        batch.barrier()?;

        self.fc_embedding
            .encode_matmul(pipes, batch, emb_norm_v, proj_emb_v, s)?;
        batch.barrier()?;

        pipes.mtp_add_broadcast(batch, proj_emb_v, proj_hid_v, h_view, s, hc, d)?;
        batch.barrier()?;

        // 3. Attention HC + Batched Pointer-Table QSA
        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.attn_hc,
            h_view,
            h_alt_view,
            None,
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }

        if let Mixer::Qsa(qsa) = &self.layer.mixer {
            qsa.in_proj
                .encode_matmul(pipes, batch, mixed_v, in_proj_v, s)?;
            batch.barrier()?;
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_p = QsaParams {
                s,
                hq: tc.num_attention_heads,
                hk: tc.num_key_value_heads,
                d: tc.head_dim,
                in_stride: qsa.in_proj.out_dim(),
                k_off: qsa.splits[0],
                v_off: qsa.splits[1],
                rotary_dim,
                offset: 0,
                max_ctx: 0,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.head_dim as f32).sqrt().recip(),
            };
            pipes.qsa_qk_rope_kv_batched(
                batch,
                in_proj_v,
                qsa.q_norm.view(),
                qsa.k_norm.view(),
                q_v,
                mtp_qsa_slots,
                qsa_p,
            )?;
            batch.barrier()?;

            // Prime-only mode stops right after appending K/V into `mtp_layer`!
            if out_draft_toks.is_none() {
                return Ok(());
            }

            pipes.qsa_dense_sdpa_gated_batched(
                batch,
                q_v,
                in_proj_v,
                mtp_qsa_slots,
                attn_gated_v,
                qsa_p,
            )?;
            batch.barrier()?;
            qsa.o_proj
                .encode_matmul(pipes, batch, attn_gated_v, block_out_v, s)?;
            batch.barrier()?;
        }

        let Some(draft_toks_out) = out_draft_toks else {
            return Ok(());
        };

        // 4. MLP HC + 256-expert Marlin MoE
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.mlp_hc,
            h_view,
            h_alt_view,
            Some(PendingInject::Bf16(block_out_v, inj_a_v)),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_b_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        let moe_f32 = encode_moe_block(batch, pipes, tc, &self.layer.mlp, scratch, s)?;
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;

        // 5. Final MTP HC (`s = B`) + 4-bit Marlin Shortlist `draft_lm_head` + Argmax
        let final_h = encode_hc_block(
            batch,
            pipes,
            &self.final_hc,
            h_view,
            h_alt_view,
            Some(if moe_f32 {
                PendingInject::F32(moe_accum_v, inj_b_v)
            } else {
                PendingInject::Bf16(block_out_v, inj_b_v)
            }),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if let Some(h_dst) = out_h {
            pipes.copy_bf16_slice(batch, final_h, h_dst, 0, 0, s * hc * d)?;
        }
        let c2o = self.vocab_map.as_ref().map(|m| m.compact_to_orig.view());
        self.draft_lm_head
            .encode_matmul(pipes, batch, mixed_v, logits_v, s)?;
        batch.barrier()?;
        if let Some((slot_descs, draft_dist_out, stage_salt)) = stochastic_draft {
            pipes.mtp_draft_sample_batched(
                batch,
                logits_v,
                slot_descs,
                c2o,
                draft_toks_out,
                draft_dist_out,
                BatchedMtpSampleParams {
                    b: s,
                    v: self.shortlist_vocab,
                    use_vocab_map: u32::from(c2o.is_some()),
                    sparse_m: MTP_SPARSE_DIST_M,
                    stage_salt,
                    mode: 0,
                },
            )?;
        } else {
            pipes.argmax_bf16_mapped(
                batch,
                logits_v,
                draft_toks_out,
                c2o,
                s,
                self.shortlist_vocab,
            )?;
        }
        batch.barrier()?;
        Ok(())
    }

    /// Packed multi-prompt MTP prefill prime (`clade:RFC-132`): runs the dense input projections
    /// (`embedding_tile`, `rms_norm`, `fc_hidden`, `fc_embedding`, `mtp_add_broadcast`, `attn_hc`,
    /// `qsa.in_proj`) ONCE across all `total_s` packed tokens instead of `B` serial `encode_step`
    /// passes (eliminating `B`-way redundant MTP weight reads AND skipping thrown-away
    /// `qsa_dense_gated` + `qsa.o_proj`!), then appends each prompt's `[off .. off + len - 1]`
    /// shifted keys/values directly into its `mtp_layer` cache.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batched_prefill_prime(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_packed: B::View<'_>,
        shifted_ids_packed: B::View<'_>,
        total_s: u32,
        offsets: &[usize],
        lens: &[u32],
        mtp_caches: &mut [Option<&mut LayerCache<B>>],
        scratch: &Scratch<B>,
    ) -> Result<()> {
        if total_s == 0 || !lens.iter().any(|&l| l > 1) {
            return Ok(());
        }
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let a = &scratch.arena;

        let emb_v = a.view(scratch.mtp_emb)?;
        let emb_norm_v = a.view(scratch.mtp_emb_norm)?;
        let proj_emb_v = a.view(scratch.mtp_proj_emb)?;
        let hid_norm_v = a.view(scratch.mtp_hid_norm)?;
        let proj_hid_v = a.view(scratch.mtp_proj_hid)?;
        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let inj_a_v = a.view(scratch.inject_a)?;

        // 1. Packed MTP input fusion across all `total_s` tokens (1x weight read!).
        pipes.embedding_tile(
            batch,
            shifted_ids_packed,
            embed.w_q.view(),
            embed.scales.view(),
            embed.biases.view(),
            emb_v,
            EmbedParams {
                s: total_s,
                d,
                hc: 1,
                bits: embed.bits,
                g: embed.group_size,
            },
        )?;
        pipes.rms_norm_full(
            batch,
            hidden_packed,
            self.pre_fc_norm_hidden.view(),
            hid_norm_v,
            total_s,
            hc * d,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        pipes.rms_norm_full(
            batch,
            emb_v,
            self.pre_fc_norm_embedding.view(),
            emb_norm_v,
            total_s,
            d,
            tc.rms_norm_eps,
        )?;
        self.fc_hidden
            .encode_matmul(pipes, batch, hid_norm_v, proj_hid_v, total_s * hc)?;
        batch.barrier()?;

        self.fc_embedding
            .encode_matmul(pipes, batch, emb_norm_v, proj_emb_v, total_s)?;
        batch.barrier()?;

        pipes.mtp_add_broadcast(batch, proj_emb_v, proj_hid_v, h_view, total_s, hc, d)?;
        batch.barrier()?;

        // 2. Packed Attention HC + QSA `in_proj` across all `total_s` tokens.
        let norm_p = HcNormParams {
            s: total_s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.attn_hc,
            h_view,
            h_alt_view,
            None,
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }

        if let Mixer::Qsa(qsa) = &self.layer.mixer {
            qsa.in_proj
                .encode_matmul(pipes, batch, mixed_v, in_proj_v, total_s)?;
            batch.barrier()?;

            let in_stride_bytes = (qsa.in_proj.out_dim() as usize) * 2;
            let q_row_bytes = (tc.num_attention_heads as usize) * (tc.head_dim as usize) * 2;
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_scale = (tc.head_dim as f32).sqrt().recip();
            let idx_scale = (tc.indexer_head_dim as f32).sqrt().recip();
            let r_idx = tc.indexer_compress_ratio.max(1);

            // 3. Concurrent per-prompt K/V + indexer append ONLY (zero wasted SDPA or o_proj!).
            for (pi, mtp_opt) in mtp_caches.iter_mut().enumerate() {
                let len = lens[pi];
                if len <= 1 {
                    continue;
                }
                let Some(LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    max_ctx,
                    offset,
                }) = mtp_opt.as_deref_mut()
                else {
                    continue;
                };
                let off = offsets[pi];
                let prefix_len = len - 1;
                let prefix_u = prefix_len as usize;
                let new_off = *offset + prefix_len;
                let in_slice =
                    in_proj_v.subslice(off * in_stride_bytes, prefix_u * in_stride_bytes)?;
                pipes.qsa_indexer_update(
                    batch,
                    in_slice,
                    qsa.idx_k_norm.view(),
                    pending_k.view(),
                    block_keys.view(),
                    IndexerParams {
                        s: prefix_len,
                        in_stride: qsa.in_proj.out_dim(),
                        idx_off: qsa.splits[2],
                        n_heads: tc.indexer_n_heads,
                        head_dim: tc.indexer_head_dim,
                        rotary_dim,
                        r: r_idx,
                        prev_offset: *offset,
                        n_blocks: new_off / r_idx,
                        block_topk: tc.indexer_budget / r_idx,
                        eps: tc.rms_norm_eps,
                        log_theta_inv,
                        scale: idx_scale,
                    },
                )?;
                pipes.qsa_qk_rope_kv(
                    batch,
                    in_slice,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v.subslice(off * q_row_bytes, prefix_u * q_row_bytes)?,
                    k_cache.view(),
                    v_cache.view(),
                    QsaParams {
                        s: prefix_len,
                        hq: tc.num_attention_heads,
                        hk: tc.num_key_value_heads,
                        d: tc.head_dim,
                        in_stride: qsa.in_proj.out_dim(),
                        k_off: qsa.splits[0],
                        v_off: qsa.splits[1],
                        rotary_dim,
                        offset: *offset,
                        max_ctx: *max_ctx,
                        eps: tc.rms_norm_eps,
                        log_theta_inv,
                        scale: qsa_scale,
                    },
                )?;
                *offset = new_off;
            }
            batch.barrier()?;
        }
        Ok(())
    }
}
