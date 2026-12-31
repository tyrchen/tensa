use super::prelude::*;

/// Encodes one tree-aware dense QSA block (`clade:DES-476` P3): applies depth-indexed RoPE,
/// tree ancestor-mask attention, and captures raw indexer keys into `saved_idx_k`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_block_tree_w8<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    saved_idx_k: B::View<'_>,
    s: u32,
    tree: SpecTreeMetaW8,
) -> Result<()> {
    let LayerCache::Qsa {
        k_cache,
        v_cache,
        max_ctx,
        offset,
        ..
    } = qcache
    else {
        return Err(EngineError::InvalidInput(
            "encode_qsa_block_tree_w8 requires dense LayerCache::Qsa".to_owned(),
        ));
    };
    if *offset + s > *max_ctx {
        return Err(EngineError::InvalidInput(format!(
            "QSA KV cache overflow: offset={} + s={s} > max_ctx={}",
            *offset, *max_ctx
        )));
    }
    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let in_proj_v = a.view(scratch.in_proj_all)?;
    let q_v = a.view(scratch.q_buf)?;
    let attn_gated_v = a.view(scratch.attn_gated)?;
    let block_out_v = a.view(scratch.block_out)?;

    qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
    batch.barrier()?;

    let rotary_dim = tc.rotary_dim();
    let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
    let qsa_p = QsaParams {
        s,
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
        scale: (tc.head_dim as f32).sqrt().recip(),
    };
    let idx_k_off = qsa.splits[2] + tc.indexer_n_heads * tc.indexer_head_dim;
    pipes.qsa_dense_gated_tree_w8(
        batch,
        in_proj_v,
        qsa.q_norm.view(),
        qsa.k_norm.view(),
        q_v,
        k_cache.view(),
        v_cache.view(),
        saved_idx_k,
        attn_gated_v,
        qsa_p,
        tree,
        idx_k_off,
        tc.indexer_head_dim,
    )?;
    *offset += s;
    batch.barrier()?;
    qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
    batch.barrier()?;
    Ok(())
}

/// Encodes one QSA attention block (used by both the 10 main QSA layers AND the 1-layer MTP head):
/// updates compact `IndexerCache` (`r=4` block keys) and automatically switches from dense
/// Flash-Decoding (`kv_len <= 2048`) to zero-copy sparse Top-512 Flash-Decoding (`kv_len > 2048`)!
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_block<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    s: u32,
) -> Result<()> {
    encode_qsa_block_with_mrope(
        batch,
        pipes,
        tc,
        qsa,
        qcache,
        scratch,
        s,
        0,
        (None, [0, 0, 0]),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_block_with_mrope<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    s: u32,
    rope_delta: i32,
    straddle_anchor: (Option<u32>, [i32; 3]),
    mm_qsa: Option<MultimodalQsaView<'_, B>>,
) -> Result<()> {
    encode_qsa_block_inner(
        batch,
        pipes,
        tc,
        qsa,
        qcache,
        scratch,
        s,
        rope_delta,
        straddle_anchor,
        mm_qsa,
        true,
        true,
    )
}

/// Encodes QSA attention core reading pre-computed `in_proj` activations from `scratch.in_proj_all`
/// and writing gated attention outputs into `scratch.attn_gated` (skipping `in_proj` and `o_proj`).
pub(crate) fn encode_qsa_core_from_in_proj<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    s: u32,
) -> Result<()> {
    encode_qsa_block_inner(
        batch,
        pipes,
        tc,
        qsa,
        qcache,
        scratch,
        s,
        0,
        (None, [0, 0, 0]),
        None,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_qsa_block_inner<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    s: u32,
    rope_delta: i32,
    straddle_anchor: (Option<u32>, [i32; 3]),
    mm_qsa: Option<MultimodalQsaView<'_, B>>,
    run_in_proj: bool,
    run_o_proj: bool,
) -> Result<()> {
    match qcache {
        LayerCache::Qsa {
            k_cache,
            v_cache,
            pending_k,
            block_keys,
            max_ctx,
            offset,
        } => {
            if *offset + s > *max_ctx {
                return Err(EngineError::InvalidInput(format!(
                    "QSA KV cache overflow: offset={} + s={s} > max_ctx={}",
                    *offset, *max_ctx
                )));
            }
            let a = &scratch.arena;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;

            if run_in_proj {
                qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
                batch.barrier()?;
            }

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
                offset: *offset,
                max_ctx: *max_ctx,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.head_dim as f32).sqrt().recip(),
            };

            let r = tc.indexer_compress_ratio.max(1);
            let new_offset = *offset + s;
            let n_blocks = new_offset / r;
            let idx_p = IndexerParams {
                s,
                in_stride: qsa.in_proj.out_dim(),
                idx_off: qsa.splits[2],
                n_heads: tc.indexer_n_heads,
                head_dim: tc.indexer_head_dim,
                rotary_dim,
                r,
                prev_offset: *offset,
                n_blocks,
                block_topk: tc.indexer_budget / r,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.indexer_head_dim as f32).sqrt().recip(),
            };

            // Multimodal 3D Interleaved MRoPE or decoupled `rope_delta != 0` path
            // (`clade:DES-508`). Text-only sessions (`mm_qsa.is_none() && rope_delta == 0`) bypass
            // this branch completely with zero overhead!
            if let Some(mm) = mm_qsa {
                let sec = tc.rope_parameters.mrope_section;
                let idx_mp = IndexerMropeParams {
                    base: idx_p,
                    mrope_t: sec[0],
                    mrope_h: sec[1],
                    mrope_w: sec[2],
                };
                let qsa_mp = QsaMropeParams {
                    base: qsa_p,
                    mrope_t: sec[0],
                    mrope_h: sec[1],
                    mrope_w: sec[2],
                };
                pipes.qsa_indexer_update_blocks_mrope(
                    batch,
                    in_proj_v,
                    qsa.idx_k_norm.view(),
                    mm.block_pos0,
                    pending_k.view(),
                    block_keys.view(),
                    idx_mp,
                )?;
                pipes.qsa_qk_mrope_kv(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    mm.pos_ids_3d,
                    q_v,
                    k_cache.view(),
                    v_cache.view(),
                    qsa_mp,
                )?;
                if new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks {
                    let q_idx_v = a.view(scratch.k_buf)?;
                    let scores_v = a.view(scratch.idx_scores)?;
                    let tok_idx_v = a.view(scratch.idx_tok_ids)?;
                    pipes.qsa_indexer_prep_q_mrope(
                        batch,
                        in_proj_v,
                        qsa.idx_q_norm.view(),
                        mm.pos_ids_3d,
                        q_idx_v,
                        idx_mp,
                    )?;
                    batch.barrier()?;
                    pipes.qsa_indexer_score(batch, q_idx_v, block_keys.view(), scores_v, idx_p)?;
                    batch.barrier()?;
                    pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
                    batch.barrier()?;
                    pipes.qsa_indexed_sdpa_only(
                        batch,
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        in_proj_v,
                        tok_idx_v,
                        attn_gated_v,
                        qsa_p,
                        idx_p,
                    )?;
                } else {
                    batch.barrier()?;
                    pipes.qsa_dense_sdpa_gated_only(
                        batch,
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        in_proj_v,
                        attn_gated_v,
                        qsa_p,
                    )?;
                }
            } else if rope_delta != 0 {
                // 1D decode or post-image text continuation with shifted MRoPE position
                // (`rope_pos_base = *offset as i32 + rope_delta`) and logical-coordinate sparse
                // indexer (preserving the exact 3D `(T, H, W)` anchor of a straddling prefill
                // block, `clade:DES-508`).
                let rope_pos_base = i32::try_from(*offset)
                    .unwrap_or(0)
                    .saturating_add(rope_delta);
                let sec = tc.rope_parameters.mrope_section;
                let idx_op = IndexerRopeOffsetParams {
                    base: idx_p,
                    rope_delta,
                    straddle_block: straddle_anchor.0.unwrap_or(u32::MAX),
                    straddle_pos_t: straddle_anchor.1[0],
                    straddle_pos_h: straddle_anchor.1[1],
                    straddle_pos_w: straddle_anchor.1[2],
                    mrope_h: sec[1],
                    mrope_w: sec[2],
                };
                pipes.qsa_indexer_update_blocks_rope_offset(
                    batch,
                    in_proj_v,
                    qsa.idx_k_norm.view(),
                    pending_k.view(),
                    block_keys.view(),
                    idx_op,
                )?;
                pipes.qsa_qk_rope_offset_kv(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    k_cache.view(),
                    v_cache.view(),
                    QsaRopeOffsetParams {
                        base: qsa_p,
                        rope_pos_base,
                        _pad0: 0,
                        _pad1: 0,
                    },
                )?;
                if new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks {
                    let q_idx_v = a.view(scratch.k_buf)?;
                    let scores_v = a.view(scratch.idx_scores)?;
                    let tok_idx_v = a.view(scratch.idx_tok_ids)?;
                    pipes.qsa_indexer_prep_q_rope_offset(
                        batch,
                        in_proj_v,
                        qsa.idx_q_norm.view(),
                        q_idx_v,
                        idx_op,
                    )?;
                    batch.barrier()?;
                    pipes.qsa_indexer_score(batch, q_idx_v, block_keys.view(), scores_v, idx_p)?;
                    batch.barrier()?;
                    pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
                    batch.barrier()?;
                    pipes.qsa_indexed_sdpa_only(
                        batch,
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        in_proj_v,
                        tok_idx_v,
                        attn_gated_v,
                        qsa_p,
                        idx_p,
                    )?;
                } else {
                    batch.barrier()?;
                    pipes.qsa_dense_sdpa_gated_only(
                        batch,
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        in_proj_v,
                        attn_gated_v,
                        qsa_p,
                    )?;
                }
            } else {
                // Always maintain compact block keys (`~2 us`), so long contexts (> 2048) are
                // ready immediately.
                pipes.qsa_indexer_update(
                    batch,
                    in_proj_v,
                    qsa.idx_k_norm.view(),
                    pending_k.view(),
                    block_keys.view(),
                    idx_p,
                )?;

                if new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks {
                    let q_idx_v = a.view(scratch.k_buf)?;
                    let scores_v = a.view(scratch.idx_scores)?;
                    let tok_idx_v = a.view(scratch.idx_tok_ids)?;
                    pipes.qsa_indexed_gated(
                        batch,
                        in_proj_v,
                        qsa.q_norm.view(),
                        qsa.k_norm.view(),
                        qsa.idx_q_norm.view(),
                        q_v,
                        q_idx_v,
                        k_cache.view(),
                        v_cache.view(),
                        block_keys.view(),
                        scores_v,
                        tok_idx_v,
                        attn_gated_v,
                        qsa_p,
                        idx_p,
                    )?;
                } else {
                    pipes.qsa_dense_gated(
                        batch,
                        in_proj_v,
                        qsa.q_norm.view(),
                        qsa.k_norm.view(),
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        attn_gated_v,
                        qsa_p,
                    )?;
                }
            }

            *offset = new_offset;
            if run_o_proj {
                batch.barrier()?;
                qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
                batch.barrier()?;
            }
            Ok(())
        }
        LayerCache::QsaPaged {
            k_pool,
            v_pool,
            pending_k,
            block_keys,
            dst_slots_buf,
            page_table_buf,
            page_table,
            offset,
        } => {
            if mm_qsa.is_some() || rope_delta != 0 {
                return Err(EngineError::InvalidInput(
                    "multimodal MRoPE / rope_delta requires contiguous LayerCache::Qsa; paged \
                     BF16 KV is not supported for vision sessions"
                        .to_owned(),
                ));
            }
            if (s as usize) > MAX_PAGED_WRITE_SLOTS {
                return Err(EngineError::InvalidInput(format!(
                    "paged QSA step width s={s} exceeds \
                     MAX_PAGED_WRITE_SLOTS={MAX_PAGED_WRITE_SLOTS}"
                )));
            }
            let new_offset = offset.checked_add(s).ok_or_else(|| {
                EngineError::InvalidInput("paged QSA KV offset + s overflow".to_owned())
            })?;
            if new_offset > page_table.max_ctx() {
                return Err(EngineError::InvalidInput(format!(
                    "paged QSA KV overflow: offset={} + s={s} > max_ctx={}",
                    *offset,
                    page_table.max_ctx()
                )));
            }

            page_table.unpin_all();
            let (dst_slots, evicted) = page_table.prepare_write_slots(*offset, s)?;
            if !evicted.is_empty() {
                return Err(EngineError::InvalidInput(format!(
                    "paged BF16 hot pool exhausted ({} pages) without cold store; increase \
                     hot_pages or enable NVMe spill",
                    page_table.hot_pages()
                )));
            }
            dst_slots_buf.write_slice(&dst_slots)?;
            page_table_buf.write_slice(page_table.logical_to_phys_slice())?;

            let a = &scratch.arena;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;
            let tok_idx_v = a.view(scratch.idx_tok_ids)?;

            if run_in_proj {
                qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
                batch.barrier()?;
            }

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
                offset: *offset,
                max_ctx: page_table.hot_tokens(),
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.head_dim as f32).sqrt().recip(),
            };

            let r = tc.indexer_compress_ratio.max(1);
            let n_blocks = new_offset / r;
            let idx_p = IndexerParams {
                s,
                in_stride: qsa.in_proj.out_dim(),
                idx_off: qsa.splits[2],
                n_heads: tc.indexer_n_heads,
                head_dim: tc.indexer_head_dim,
                rotary_dim,
                r,
                prev_offset: *offset,
                n_blocks,
                block_topk: tc.indexer_budget / r,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.indexer_head_dim as f32).sqrt().recip(),
            };

            pipes.qsa_indexer_update(
                batch,
                in_proj_v,
                qsa.idx_k_norm.view(),
                pending_k.view(),
                block_keys.view(),
                idx_p,
            )?;

            if new_offset > tc.indexer_budget {
                if n_blocks > scratch.max_idx_blocks {
                    return Err(EngineError::InvalidInput(format!(
                        "paged QSA scratch max_idx_blocks={} < required n_blocks={n_blocks}",
                        scratch.max_idx_blocks
                    )));
                }
                let q_idx_v = a.view(scratch.k_buf)?;
                let scores_v = a.view(scratch.idx_scores)?;
                pipes.qsa_qk_rope_kv_paged(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    k_pool.view(),
                    v_pool.view(),
                    dst_slots_buf.view(),
                    qsa_p,
                )?;
                pipes.qsa_indexer_prep_q(
                    batch,
                    in_proj_v,
                    qsa.idx_q_norm.view(),
                    q_idx_v,
                    idx_p,
                )?;
                batch.barrier()?;
                pipes.qsa_indexer_score(batch, q_idx_v, block_keys.view(), scores_v, idx_p)?;
                batch.barrier()?;
                pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
                batch.barrier()?;
                let sel_k = idx_p
                    .block_topk
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(idx_p.r))
                    .ok_or_else(|| {
                        EngineError::InvalidInput("paged QSA sel_k overflow".to_owned())
                    })?;
                let n_elems = s.checked_mul(sel_k).ok_or_else(|| {
                    EngineError::InvalidInput("paged QSA remap n_elems overflow".to_owned())
                })?;
                pipes.qsa_remap_tok_indices(
                    batch,
                    tok_idx_v,
                    page_table_buf.view(),
                    QsaRemapParams {
                        n_elems,
                        num_logical_pages: page_table.num_logical_pages(),
                        page_shift: PAGE_SHIFT,
                        page_mask: PAGE_MASK,
                    },
                )?;
                batch.barrier()?;
                pipes.qsa_indexed_sdpa_only(
                    batch,
                    q_v,
                    k_pool.view(),
                    v_pool.view(),
                    in_proj_v,
                    tok_idx_v,
                    attn_gated_v,
                    qsa_p,
                    idx_p,
                )?;
            } else {
                pipes.qsa_qk_rope_kv_paged(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    k_pool.view(),
                    v_pool.view(),
                    dst_slots_buf.view(),
                    qsa_p,
                )?;
                pipes.qsa_fill_dense_paged_indices(
                    batch,
                    tok_idx_v,
                    page_table_buf.view(),
                    QsaDenseIdxParams {
                        s,
                        sel_k: new_offset,
                        offset: *offset,
                        num_logical_pages: page_table.num_logical_pages(),
                        page_shift: PAGE_SHIFT,
                        page_mask: PAGE_MASK,
                    },
                )?;
                batch.barrier()?;
                pipes.qsa_indexed_sdpa_with_sel_k(
                    batch,
                    q_v,
                    k_pool.view(),
                    v_pool.view(),
                    in_proj_v,
                    tok_idx_v,
                    attn_gated_v,
                    qsa_p,
                    new_offset,
                )?;
            }

            *offset = new_offset;
            if run_o_proj {
                batch.barrier()?;
                qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
                batch.barrier()?;
            }
            Ok(())
        }
        LayerCache::QsaPagedQ4 {
            kv_pool,
            pending_k,
            block_keys_i8,
            block_scales,
            dst_slots_buf,
            page_table_buf,
            page_table,
            offset,
            ..
        } => {
            if mm_qsa.is_some() || rope_delta != 0 {
                return Err(EngineError::InvalidInput(
                    "multimodal MRoPE / rope_delta requires contiguous LayerCache::Qsa; paged Q4 \
                     KV is not supported for vision sessions"
                        .to_owned(),
                ));
            }
            if (s as usize) > MAX_PAGED_WRITE_SLOTS {
                return Err(EngineError::InvalidInput(format!(
                    "paged Q4 QSA step width s={s} exceeds \
                     MAX_PAGED_WRITE_SLOTS={MAX_PAGED_WRITE_SLOTS}"
                )));
            }
            let new_offset = offset.checked_add(s).ok_or_else(|| {
                EngineError::InvalidInput("paged Q4 QSA KV offset + s overflow".to_owned())
            })?;
            if new_offset > page_table.max_ctx() {
                return Err(EngineError::InvalidInput(format!(
                    "paged Q4 QSA KV overflow: offset={} + s={s} > max_ctx={}",
                    *offset,
                    page_table.max_ctx()
                )));
            }

            page_table.unpin_all();
            let (dst_slots, evicted) = page_table.prepare_write_slots(*offset, s)?;
            if !evicted.is_empty() {
                return Err(EngineError::InvalidInput(format!(
                    "paged Q4 hot pool exhausted ({} pages) without cold store; increase \
                     hot_pages or enable NVMe spill",
                    page_table.hot_pages()
                )));
            }
            dst_slots_buf.write_slice(&dst_slots)?;
            page_table_buf.write_slice(page_table.logical_to_phys_slice())?;

            let a = &scratch.arena;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;
            let tok_idx_v = a.view(scratch.idx_tok_ids)?;

            if run_in_proj {
                qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
                batch.barrier()?;
            }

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
                offset: *offset,
                max_ctx: page_table.hot_tokens(),
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.head_dim as f32).sqrt().recip(),
            };

            let r = tc.indexer_compress_ratio.max(1);
            let n_blocks = new_offset / r;
            let idx_p = IndexerParams {
                s,
                in_stride: qsa.in_proj.out_dim(),
                idx_off: qsa.splits[2],
                n_heads: tc.indexer_n_heads,
                head_dim: tc.indexer_head_dim,
                rotary_dim,
                r,
                prev_offset: *offset,
                n_blocks,
                block_topk: tc.indexer_budget / r,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.indexer_head_dim as f32).sqrt().recip(),
            };

            pipes.qsa_indexer_update_q8(
                batch,
                in_proj_v,
                qsa.idx_k_norm.view(),
                pending_k.view(),
                block_keys_i8.view(),
                block_scales.view(),
                idx_p,
            )?;

            if new_offset > tc.indexer_budget {
                if n_blocks > scratch.max_idx_blocks {
                    return Err(EngineError::InvalidInput(format!(
                        "paged Q4 QSA scratch max_idx_blocks={} < required n_blocks={n_blocks}",
                        scratch.max_idx_blocks
                    )));
                }
                let q_idx_v = a.view(scratch.k_buf)?;
                let scores_v = a.view(scratch.idx_scores)?;
                pipes.qsa_qk_rope_kv_q4_paged(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    kv_pool.view(),
                    dst_slots_buf.view(),
                    qsa_p,
                )?;
                pipes.qsa_indexer_prep_q(
                    batch,
                    in_proj_v,
                    qsa.idx_q_norm.view(),
                    q_idx_v,
                    idx_p,
                )?;
                batch.barrier()?;
                pipes.qsa_indexer_score_q8(
                    batch,
                    q_idx_v,
                    block_keys_i8.view(),
                    block_scales.view(),
                    scores_v,
                    idx_p,
                )?;
                batch.barrier()?;
                pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
                batch.barrier()?;
                let sel_k = idx_p
                    .block_topk
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(idx_p.r))
                    .ok_or_else(|| {
                        EngineError::InvalidInput("paged Q4 QSA sel_k overflow".to_owned())
                    })?;
                let n_elems = s.checked_mul(sel_k).ok_or_else(|| {
                    EngineError::InvalidInput("paged Q4 QSA remap n_elems overflow".to_owned())
                })?;
                pipes.qsa_remap_tok_indices(
                    batch,
                    tok_idx_v,
                    page_table_buf.view(),
                    QsaRemapParams {
                        n_elems,
                        num_logical_pages: page_table.num_logical_pages(),
                        page_shift: PAGE_SHIFT,
                        page_mask: PAGE_MASK,
                    },
                )?;
                batch.barrier()?;
                pipes.qsa_indexed_sdpa_q4_only(
                    batch,
                    q_v,
                    kv_pool.view(),
                    in_proj_v,
                    tok_idx_v,
                    attn_gated_v,
                    qsa_p,
                    idx_p,
                )?;
            } else {
                pipes.qsa_qk_rope_kv_q4_paged(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    kv_pool.view(),
                    dst_slots_buf.view(),
                    qsa_p,
                )?;
                pipes.qsa_fill_dense_paged_indices(
                    batch,
                    tok_idx_v,
                    page_table_buf.view(),
                    QsaDenseIdxParams {
                        s,
                        sel_k: new_offset,
                        offset: *offset,
                        num_logical_pages: page_table.num_logical_pages(),
                        page_shift: PAGE_SHIFT,
                        page_mask: PAGE_MASK,
                    },
                )?;
                batch.barrier()?;
                pipes.qsa_indexed_sdpa_q4_with_sel_k(
                    batch,
                    q_v,
                    kv_pool.view(),
                    in_proj_v,
                    tok_idx_v,
                    attn_gated_v,
                    qsa_p,
                    new_offset,
                )?;
            }

            *offset = new_offset;
            if run_o_proj {
                batch.barrier()?;
                qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
                batch.barrier()?;
            }
            Ok(())
        }
        LayerCache::DeltaNet { .. } | LayerCache::QsaFrozenQ8 { .. } => Err(
            EngineError::InvalidInput("expected live QSA cache slot for QSA layer".to_owned()),
        ),
    }
}
