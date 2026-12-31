use std::sync::atomic::Ordering;

use tensa_qwen4_backend::{
    Backend, CommandList, DFlashAttnParams, DFlashConvParams, DFlashNormParams,
    DFlashSelectorParams, DFlashTopKParams, DeviceBuffer, Qwen4Kernels,
};

use super::{
    DFLASH2_MAX_BLOCK, DFLASH2_SPARSE_M, DFLASH2_TOPK_TILES, DFlash2Model, DFlash2Session,
    config::{CodebookStorage, DFlash2KvRing, DraftLinear},
    quant::{f32_to_bf16_bits, select_bpe_prefix_tier, slice_quant_rows_range},
};
use crate::engine::{
    error::{EngineError, Result},
    model::LinearWeight,
    mtp::SamplingConfig,
    vocab::VocabProjectionMap,
};

impl<B: Backend> DFlash2Model<B> {
    /// Shared DRY encoder for `[optional tail ctx ingest -> 5-layer DFlash2 backbone at
    /// `backbone_len` -> `selector_proj` + `lm_head` + `topk` on `drafts` rows -> optional GPU
    /// `dflash_selector_walk_i8`]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_draft_graph(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        sess: &DFlash2Session<B>,
        anchor_tok: u32,
        tail_rows: usize,
        drafts: usize,
        lm_head: &LinearWeight<B>,
        vocab_map: Option<&VocabProjectionMap<B>>,
        head_prefix: u32,
        head_tail_start: u32,
        out_verify_ids: Option<B::View<'_>>,
        emit_lattice: bool,
        sampling: SamplingConfig,
        selector_seed: u32,
    ) -> Result<()> {
        let c = &self.config;
        let block_len = self.backbone_len(drafts);
        let active_vocab = lm_head.out_dim();

        if tail_rows > 0 {
            self.encode_ctx_ingest_slice(
                pipes,
                batch,
                sess,
                sess.s_ctx_bf16.view(),
                sess.fed as u32,
                tail_rows as u32,
            )?;
        }
        let total_ctx = (sess.fed + tail_rows) as u32;

        // Layer 0 input RMSNorm (BF16 in -> BF16 out, FP32 reduction)
        pipes.dflash_rms_norm_bf16(
            batch,
            sess.s_h_bf16.view(),
            self.layers[0].input_norm.view(),
            sess.s_x_bf16.view(),
            DFlashNormParams {
                m: block_len,
                dim: c.hidden_size,
                out_bf16: 1,
                eps: c.rms_norm_eps,
            },
        )?;
        batch.barrier()?;

        // All 5 DFlash2 Transformer layers in ONE zero-conversion BF16 command list!
        for (li, layer) in self.layers.iter().enumerate() {
            layer.attn_kproj.encode_bf16(
                pipes,
                batch,
                sess.s_x_bf16.view(),
                sess.s_dyn_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;
            pipes.dflash_conv_prepare_bf16(
                batch,
                sess.s_x_bf16.view(),
                sess.s_dyn_bf16.view(),
                layer.attn_base.view(),
                sess.s_x_prep_bf16.view(),
                DFlashConvParams {
                    hidden: c.hidden_size,
                    length: block_len,
                    ks: c.conv_kernel_size,
                    group_size: c.conv_group_size,
                    set: 0,
                    skip_first: 0,
                    write_bf16: 1,
                    eps: c.rms_norm_eps,
                },
            )?;
            batch.barrier()?;

            // Concurrent Q / K / V projections -> single barrier
            layer.q_proj.encode_bf16(
                pipes,
                batch,
                sess.s_x_prep_bf16.view(),
                sess.s_q_bf16.view(),
                block_len,
            )?;
            layer.k_proj.encode_bf16(
                pipes,
                batch,
                sess.s_x_prep_bf16.view(),
                sess.s_pk_bf16.view(),
                block_len,
            )?;
            layer.v_proj.encode_bf16(
                pipes,
                batch,
                sess.s_x_prep_bf16.view(),
                sess.s_pv_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;

            let attn_p = DFlashAttnParams {
                block_len,
                nq: c.num_attention_heads,
                nk: c.num_key_value_heads,
                hd: c.head_dim,
                ring_cap: c.sliding_window,
                window: c.sliding_window,
                total_ctx,
                causal: u32::from(c.is_causal),
                out_bf16: 1,
                eps: c.rms_norm_eps,
                theta: c.rope_theta,
                pad0: 0,
            };
            match &sess.kv_ring {
                DFlash2KvRing::Ring8 { kv_i8, scales } => pipes.dflash_attn_gqa_i8(
                    batch,
                    sess.s_q_bf16.view(),
                    kv_i8[li].view(),
                    scales[li].view(),
                    sess.s_pk_bf16.view(),
                    sess.s_pv_bf16.view(),
                    sess.s_attn_bf16.view(),
                    layer.q_norm.view(),
                    layer.k_norm.view(),
                    attn_p,
                )?,
                DFlash2KvRing::Bf16(rings) => pipes.dflash_attn_gqa_bf16(
                    batch,
                    sess.s_q_bf16.view(),
                    rings[li].view(),
                    sess.s_pk_bf16.view(),
                    sess.s_pv_bf16.view(),
                    sess.s_attn_bf16.view(),
                    layer.q_norm.view(),
                    layer.k_norm.view(),
                    attn_p,
                )?,
            }
            batch.barrier()?;

            layer.o_proj.encode_bf16(
                pipes,
                batch,
                sess.s_attn_bf16.view(),
                sess.s_branch_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;
            pipes.dflash_conv_res_norm_bf16(
                batch,
                sess.s_branch_bf16.view(),
                sess.s_dyn_bf16.view(),
                layer.attn_base.view(),
                sess.s_h.view(),
                layer.post_norm.view(),
                sess.s_x_bf16.view(),
                DFlashConvParams {
                    hidden: c.hidden_size,
                    length: block_len,
                    ks: c.conv_kernel_size,
                    group_size: c.conv_group_size,
                    set: 1,
                    skip_first: 0,
                    write_bf16: 1,
                    eps: c.rms_norm_eps,
                },
            )?;
            batch.barrier()?;

            layer.mlp_kproj.encode_bf16(
                pipes,
                batch,
                sess.s_x_bf16.view(),
                sess.s_dyn_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;
            pipes.dflash_conv_prepare_bf16(
                batch,
                sess.s_x_bf16.view(),
                sess.s_dyn_bf16.view(),
                layer.mlp_base.view(),
                sess.s_x_prep_bf16.view(),
                DFlashConvParams {
                    hidden: c.hidden_size,
                    length: block_len,
                    ks: c.conv_kernel_size,
                    group_size: c.conv_group_size,
                    set: 0,
                    skip_first: 0,
                    write_bf16: 1,
                    eps: c.rms_norm_eps,
                },
            )?;
            batch.barrier()?;

            if let (DraftLinear::Mxfp(gm), DraftLinear::Mxfp(um)) =
                (&layer.gate_proj, &layer.up_proj)
                && pipes.has_metal41_mxfp_nax()
            {
                pipes.mxfp4_swiglu(
                    batch,
                    sess.s_x_prep_bf16.view(),
                    gm.as_view(),
                    um.as_view(),
                    sess.s_mlp_bf16.view(),
                    block_len,
                )?;
                batch.barrier()?;
            } else {
                layer.gate_proj.encode_bf16(
                    pipes,
                    batch,
                    sess.s_x_prep_bf16.view(),
                    sess.s_gate_bf16.view(),
                    block_len,
                )?;
                layer.up_proj.encode_bf16(
                    pipes,
                    batch,
                    sess.s_x_prep_bf16.view(),
                    sess.s_up_bf16.view(),
                    block_len,
                )?;
                batch.barrier()?;
                pipes.dflash_swiglu_elem_bf16(
                    batch,
                    sess.s_gate_bf16.view(),
                    sess.s_up_bf16.view(),
                    sess.s_mlp_bf16.view(),
                    block_len * c.intermediate_size,
                )?;
                batch.barrier()?;
            }
            layer.down_proj.encode_bf16(
                pipes,
                batch,
                sess.s_mlp_bf16.view(),
                sess.s_branch_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;

            let is_last = li + 1 == self.layers.len();
            let (norm_w, dst_bf16, skip_first) = if is_last {
                (self.final_norm.view(), sess.s_norm_bf16.view(), 1_u32)
            } else {
                (
                    self.layers[li + 1].input_norm.view(),
                    sess.s_x_bf16.view(),
                    0_u32,
                )
            };
            pipes.dflash_conv_res_norm_bf16(
                batch,
                sess.s_branch_bf16.view(),
                sess.s_dyn_bf16.view(),
                layer.mlp_base.view(),
                sess.s_h.view(),
                norm_w,
                dst_bf16,
                DFlashConvParams {
                    hidden: c.hidden_size,
                    length: block_len,
                    ks: c.conv_kernel_size,
                    group_size: c.conv_group_size,
                    set: 1,
                    skip_first,
                    write_bf16: 1,
                    eps: c.rms_norm_eps,
                },
            )?;
            batch.barrier()?;
        }

        // Concurrent CandidateSelector hidden_projection + shared `lm_head` -> GPU Top-K
        // sliced to ONLY the `drafts` rows (even when bidirectional backbone ran full
        // `block_size`).
        let drafts_u32 = drafts as u32;
        self.selector_proj.encode_bf16(
            pipes,
            batch,
            sess.s_norm_bf16.view(),
            sess.s_proj_bf16.view(),
            drafts_u32,
        )?;

        let use_subrange = head_prefix > 0
            && head_tail_start > head_prefix
            && head_tail_start < active_vocab
            && matches!(lm_head, LinearWeight::Raw(_));
        let topk_params = if use_subrange && let LinearWeight::Raw(q) = lm_head {
            let pfx_w = q.slice_rows_view(head_prefix)?;
            pipes.qmv_or_qmm(
                batch,
                sess.s_norm_bf16.view(),
                pfx_w,
                sess.s_logits_bf16.view(),
                drafts_u32,
            )?;
            let tail_rows_v = active_vocab - head_tail_start;
            let tail_w = slice_quant_rows_range(q, head_tail_start, tail_rows_v)?;
            pipes.qmv_or_qmm(
                batch,
                sess.s_norm_bf16.view(),
                tail_w,
                sess.s_tail_logits_bf16.view(),
                drafts_u32,
            )?;
            let ptiles = head_prefix.div_ceil(512).clamp(1, DFLASH2_TOPK_TILES - 1);
            DFlashTopKParams {
                vocab: active_vocab,
                tiles: ptiles + 1,
                k: c.selector_top_k,
                prefix: head_prefix,
                tail_start: head_tail_start,
                pad0: 0,
            }
        } else {
            lm_head.encode_matmul(
                pipes,
                batch,
                sess.s_norm_bf16.view(),
                sess.s_logits_bf16.view(),
                drafts_u32,
            )?;
            let tiles = active_vocab.div_ceil(32).clamp(1, DFLASH2_TOPK_TILES);
            DFlashTopKParams {
                vocab: active_vocab,
                tiles,
                k: c.selector_top_k,
                prefix: 0,
                tail_start: 0,
                pad0: 0,
            }
        };
        batch.barrier()?;
        pipes.dflash_topk_bf16(
            batch,
            sess.s_logits_bf16.view(),
            sess.s_tail_logits_bf16.view(),
            sess.s_topk_tiles.view(),
            sess.s_topk_out.view(),
            drafts_u32,
            topk_params,
        )?;

        if let (
            CodebookStorage::GpuInt8 {
                q: pred_q,
                scales: pred_sc,
            },
            CodebookStorage::GpuInt8 {
                q: succ_q,
                scales: succ_sc,
            },
        ) = (&self.pred_cb, &self.succ_cb)
        {
            let vm_view = vocab_map.map(|vm| vm.compact_to_orig.view());
            let use_vm = u32::from(vm_view.is_some());
            let inv_temp = if sampling.is_greedy() {
                0.0
            } else {
                1.0 / sampling.temperature
            };
            let sel_params = DFlashSelectorParams {
                anchor_tok,
                drafts: drafts_u32,
                k: c.selector_top_k,
                rank: c.selector_rank,
                vocab_size: c.vocab_size as u32,
                use_vocab_map: use_vm,
                use_selector: u32::from(self.use_selector),
                sparse_m: DFLASH2_SPARSE_M as u32,
                inv_temp,
                top_p: sampling.top_p,
                min_p: sampling.min_p,
                top_k: sampling.top_k,
                rng_seed: selector_seed,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            if emit_lattice {
                batch.barrier()?;
                pipes.dflash_selector_lattice_i8(
                    batch,
                    sess.s_proj_bf16.view(),
                    sess.s_topk_out.view(),
                    pred_q.view(),
                    pred_sc.view(),
                    succ_q.view(),
                    succ_sc.view(),
                    vm_view,
                    sess.s_lattice_ids.view(),
                    sess.s_lattice_lps.view(),
                    sel_params,
                )?;
            } else if let Some(verify_ids_dst) = out_verify_ids {
                batch.barrier()?;
                pipes.dflash_selector_walk_i8(
                    batch,
                    sess.s_proj_bf16.view(),
                    sess.s_topk_out.view(),
                    pred_q.view(),
                    pred_sc.view(),
                    succ_q.view(),
                    succ_sc.view(),
                    vm_view,
                    verify_ids_dst,
                    sess.s_draft_ids.view(),
                    sess.s_draft_dist.view(),
                    sess.s_probs.view(),
                    sel_params,
                )?;
            }
        }
        Ok(())
    }

    /// Single-sync fused DFlash2 encoder (`clade:DES-476` P1): encodes `[ctx_ingest -> 5-layer
    /// backbone -> lm_head -> topk -> dflash_selector_walk_i8]` directly into the caller's
    /// target-verification `batch`, writing `[anchor_tok, draft_0..draft_{k-1}]` straight into
    /// `out_verify_ids` (and sparse `q` distribution into `sess.s_draft_dist` for exact Leviathan
    /// rejection sampling) with ZERO intermediate GPU synchronization!
    ///
    /// Returns the number of drafted tokens `k` (`1..=cap_drafts`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_propose_into(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        sess: &mut DFlash2Session<B>,
        anchor_tok: u32,
        anchor_emb: &[f32],
        lm_head: &LinearWeight<B>,
        vocab_map: Option<&VocabProjectionMap<B>>,
        out_verify_ids: Option<B::View<'_>>,
        drafts: usize,
        sampling: SamplingConfig,
        selector_seed: u32,
    ) -> Result<usize> {
        let drafts = drafts.min(self.max_drafts());
        if drafts == 0 {
            return Ok(0);
        }
        let c = &self.config;
        let h = c.hidden_size as usize;
        if anchor_emb.len() != h {
            return Err(EngineError::InvalidInput(format!(
                "DFlash2 anchor_emb len {} != hidden_size {h}",
                anchor_emb.len()
            )));
        }

        // Flush bulk pending rows if > DFLASH2_MAX_BLOCK; steady-state decode always has <= 8.
        self.ingest_pending_up_to(ctx, pipes, sess, DFLASH2_MAX_BLOCK)?;
        let tail_rows = sess.pending.len() / sess.concat_dim;
        if tail_rows > 0 {
            sess.s_ctx_bf16.write_slice(&sess.pending)?;
        }

        let block_len = self.backbone_len(drafts) as usize;
        sess.host_h_f32[..h].copy_from_slice(anchor_emb);
        for (dst, &v) in sess.host_h_bf16[..h].iter_mut().zip(anchor_emb.iter()) {
            *dst = f32_to_bf16_bits(v);
        }
        sess.s_h.write_slice(&sess.host_h_f32[..block_len * h])?;
        sess.s_h_bf16
            .write_slice(&sess.host_h_bf16[..block_len * h])?;

        sess.observe_tokens(&[anchor_tok]);
        let active_vocab = lm_head.out_dim();
        let (head_prefix, head_tail_start) =
            if self.vocab_subset && vocab_map.is_none() && (active_vocab as usize) >= 163_840 {
                select_bpe_prefix_tier(sess.seen_max_regular, sess.tail_start, active_vocab)
            } else {
                (0_u32, 0_u32)
            };

        let verify_ids_v = match out_verify_ids {
            Some(v) => B::reborrow(v),
            None => sess.s_verify_ids.view(),
        };
        self.encode_draft_graph(
            pipes,
            batch,
            sess,
            anchor_tok,
            tail_rows,
            drafts,
            lm_head,
            vocab_map,
            head_prefix,
            head_tail_start,
            Some(verify_ids_v),
            false,
            sampling,
            selector_seed,
        )?;

        sess.fed += tail_rows;
        sess.pending.clear();
        self.ingest_tokens.fetch_add(tail_rows, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.drafted_tokens.fetch_add(drafts, Ordering::Relaxed);
        Ok(drafts)
    }
}
