use super::prelude::*;

/// Encodes one QSA attention block backed by `LayerCache::QsaPagedQ4` with an attached
/// [`crate::engine::NvmeColdStore`] (`clade:DES-458`, Phase 3).
///
/// - **Zero-sync fast path**: while `!page_table.has_spilled()` (all written tokens fit in the GPU
///   hot pool), runs in the existing single `batch` with zero `commit_and_wait()` and zero disk IO.
/// - **On-demand NVMe paging path**: once cold pages have spilled to NVMe, commits after
///   `qsa_indexer_topk`, reads back `tok_indices`, flushes any dirty evicted pages to NVMe, faults
///   missing cold pages directly into `kv_pool`, and runs either 1-pass
///   `qsa_indexed_sdpa_q4_with_sel_k` (when all selected pages fit in `hot_pages`) or exact FP32
///   multi-pass online-softmax `qsa_indexed_sdpa_q4_accum` (when `distinct_pages > hot_pages`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn encode_qsa_block_nvme<B: Backend>(
    ctx: &B,
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    host_tok_idx_buf: &mut Option<B::Buffer>,
    q4_accum_buf: &mut Option<B::Buffer>,
    s: u32,
) -> Result<()> {
    let LayerCache::QsaPagedQ4 {
        kv_pool,
        page_bytes,
        pending_k,
        block_keys_i8,
        block_scales,
        dst_slots_buf,
        page_table_buf,
        page_table,
        cold_store: Some(cold_store),
        offset,
    } = qcache
    else {
        return encode_qsa_block(batch, pipes, tc, qsa, qcache, scratch, s);
    };

    if (s as usize) > MAX_PAGED_WRITE_SLOTS {
        return Err(EngineError::InvalidInput(format!(
            "paged NVMe QSA step width s={s} exceeds MAX_PAGED_WRITE_SLOTS={MAX_PAGED_WRITE_SLOTS}"
        )));
    }
    let new_offset = offset.checked_add(s).ok_or_else(|| {
        EngineError::InvalidInput("paged NVMe QSA KV offset + s overflow".to_owned())
    })?;
    if new_offset > page_table.max_ctx() {
        return Err(EngineError::InvalidInput(format!(
            "paged NVMe QSA KV overflow: offset={} + s={s} > max_ctx={}",
            *offset,
            page_table.max_ctx()
        )));
    }

    let page_bytes = *page_bytes;
    let flush_evicted = |evicted: &[crate::engine::paged_kv::EvictedPage],
                         pool: &B::Buffer,
                         cs: &mut crate::engine::nvme_store::NvmeColdStore|
     -> Result<()> {
        if !evicted.iter().any(|e| e.dirty) {
            return Ok(());
        }
        if pool.placement() == Placement::Host {
            // Apple Metal unified memory: zero-copy direct (parallel) `pwrite` from GPU buffer!
            let bytes = pool.as_bytes()?;
            let mut batch_pages: Vec<(u32, &[u8])> = Vec::with_capacity(evicted.len());
            for ev in evicted {
                if ev.dirty {
                    let off = (ev.phys_page as usize)
                        .checked_mul(page_bytes)
                        .ok_or_else(|| {
                            EngineError::InvalidInput(
                                "kv_pool page byte offset overflow".to_owned(),
                            )
                        })?;
                    let end = off.checked_add(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page byte end overflow".to_owned())
                    })?;
                    let slice = bytes.get(off..end).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page slice out of bounds".to_owned())
                    })?;
                    batch_pages.push((ev.logical_page, slice));
                }
            }
            cs.write_pages_batch(&batch_pages)?;
        } else {
            // NVIDIA CUDA discrete VRAM: 40 KiB D2H DMA via reusable host staging buffer.
            let mut stage = vec![0_u8; page_bytes];
            for ev in evicted {
                if ev.dirty {
                    let off = (ev.phys_page as usize)
                        .checked_mul(page_bytes)
                        .ok_or_else(|| {
                            EngineError::InvalidInput(
                                "kv_pool page byte offset overflow".to_owned(),
                            )
                        })?;
                    ctx.read_device_bytes_at(pool, off, &mut stage)?;
                    cs.write_page(ev.logical_page, &stage)?;
                }
            }
        }
        Ok(())
    };
    let load_faulted = |faulted: &[crate::engine::paged_kv::PageFault],
                        pool: &mut B::Buffer,
                        cs: &crate::engine::nvme_store::NvmeColdStore|
     -> Result<()> {
        if faulted.is_empty() {
            return Ok(());
        }
        if pool.placement() == Placement::Host {
            // Apple Metal unified memory: zero-copy direct (parallel) `pread` into GPU buffer!
            let bytes = pool.as_mut_bytes()?;
            if faulted.len() < 8 {
                for flt in faulted {
                    let off = (flt.phys_page as usize)
                        .checked_mul(page_bytes)
                        .ok_or_else(|| {
                            EngineError::InvalidInput(
                                "kv_pool page byte offset overflow".to_owned(),
                            )
                        })?;
                    let end = off.checked_add(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page byte end overflow".to_owned())
                    })?;
                    let slice = bytes.get_mut(off..end).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page slice out of bounds".to_owned())
                    })?;
                    cs.read_page(flt.logical_page, slice)?;
                }
            } else {
                let mut pp_to_lp: Vec<Option<u32>> = vec![None; bytes.len() / page_bytes];
                for flt in faulted {
                    let slot = pp_to_lp.get_mut(flt.phys_page as usize).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool phys_page out of bounds".to_owned())
                    })?;
                    *slot = Some(flt.logical_page);
                }
                let mut jobs: Vec<(u32, &mut [u8])> = Vec::with_capacity(faulted.len());
                for (pp, slice) in bytes.chunks_exact_mut(page_bytes).enumerate() {
                    if let Some(lp) = pp_to_lp.get(pp).copied().flatten() {
                        jobs.push((lp, slice));
                    }
                }
                cs.read_pages_batch(&mut jobs)?;
            }
        } else {
            // NVIDIA CUDA discrete VRAM: `pread` -> 40 KiB stream-ordered H2D DMA into HBM!
            let mut stage = vec![0_u8; page_bytes];
            for flt in faulted {
                let off = (flt.phys_page as usize)
                    .checked_mul(page_bytes)
                    .ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page byte offset overflow".to_owned())
                    })?;
                cs.read_page(flt.logical_page, &mut stage)?;
                ctx.write_device_bytes_at(pool, off, &stage)?;
            }
        }
        Ok(())
    };

    page_table.unpin_all();
    let (dst_slots, write_evicted) = page_table.prepare_write_slots(*offset, s)?;
    flush_evicted(&write_evicted, kv_pool, cold_store)?;
    dst_slots_buf.write_slice(&dst_slots)?;
    page_table_buf.write_slice(page_table.logical_to_phys_slice())?;

    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let in_proj_v = a.view(scratch.in_proj_all)?;
    let q_v = a.view(scratch.q_buf)?;
    let attn_gated_v = a.view(scratch.attn_gated)?;
    let block_out_v = a.view(scratch.block_out)?;
    let tok_idx_v = a.view(scratch.idx_tok_ids)?;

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

    // Fast zero-sync path while every page still fits inside the GPU hot pool.
    if !page_table.has_spilled() {
        if new_offset > tc.indexer_budget {
            if n_blocks > scratch.max_idx_blocks {
                return Err(EngineError::InvalidInput(format!(
                    "paged NVMe QSA scratch max_idx_blocks={} < required n_blocks={n_blocks}",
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
            pipes.qsa_indexer_prep_q(batch, in_proj_v, qsa.idx_q_norm.view(), q_idx_v, idx_p)?;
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
                    EngineError::InvalidInput("paged NVMe QSA sel_k overflow".to_owned())
                })?;
            let n_elems = s.checked_mul(sel_k).ok_or_else(|| {
                EngineError::InvalidInput("paged NVMe QSA remap n_elems overflow".to_owned())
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
        batch.barrier()?;
        qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
        batch.barrier()?;
        return Ok(());
    }

    // On-demand NVMe paging path: at least one logical page has spilled to cold storage.
    let is_sparse = new_offset > tc.indexer_budget;
    let sel_k = if is_sparse {
        if n_blocks > scratch.max_idx_blocks {
            return Err(EngineError::InvalidInput(format!(
                "paged NVMe QSA scratch max_idx_blocks={} < required n_blocks={n_blocks}",
                scratch.max_idx_blocks
            )));
        }
        idx_p
            .block_topk
            .checked_add(1)
            .and_then(|v| v.checked_mul(idx_p.r))
            .ok_or_else(|| EngineError::InvalidInput("paged NVMe QSA sel_k overflow".to_owned()))?
    } else {
        new_offset
    };
    let n_idx_elems = (s as usize).checked_mul(sel_k as usize).ok_or_else(|| {
        EngineError::InvalidInput("paged NVMe QSA n_idx_elems overflow".to_owned())
    })?;
    let idx_bytes = n_idx_elems
        .checked_mul(4)
        .ok_or_else(|| EngineError::InvalidInput("paged NVMe QSA idx_bytes overflow".to_owned()))?;
    let need_grow_idx = host_tok_idx_buf
        .as_ref()
        .is_none_or(|b| b.len_bytes() < idx_bytes);
    if need_grow_idx {
        // Flush any in-flight GPU work referencing the old `host_tok_idx_buf` before replacing it.
        let prev = std::mem::replace(batch, ctx.begin_concurrent_batch(true)?);
        prev.commit_and_wait()?;
        *host_tok_idx_buf = Some(ctx.alloc_buffer(idx_bytes.max(64), Placement::Host)?);
    }
    let idx_buf = host_tok_idx_buf
        .as_mut()
        .ok_or_else(|| EngineError::InvalidInput("missing host_tok_idx_buf".to_owned()))?;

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
    if is_sparse {
        let q_idx_v = a.view(scratch.k_buf)?;
        let scores_v = a.view(scratch.idx_scores)?;
        pipes.qsa_indexer_prep_q(batch, in_proj_v, qsa.idx_q_norm.view(), q_idx_v, idx_p)?;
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
        pipes.qsa_indexer_topk(batch, scores_v, idx_buf.view(), idx_p)?;
    }

    // Commit & wait so `kv_pool` (new tail tokens) and `idx_buf` (selected logical indices) are
    // visible to the CPU before paging.
    let prev = std::mem::replace(batch, ctx.begin_concurrent_batch(true)?);
    prev.commit_and_wait()?;

    let mut logical_indices: Vec<i32> = if is_sparse {
        let raw = idx_buf.as_bytes()?;
        let mut out = Vec::with_capacity(n_idx_elems);
        for &chunk in raw
            .get(..idx_bytes)
            .ok_or_else(|| {
                EngineError::InvalidInput("host_tok_idx_buf shorter than expected".to_owned())
            })?
            .as_chunks::<4>()
            .0
        {
            out.push(i32::from_ne_bytes(chunk));
        }
        out
    } else {
        let mut out = Vec::with_capacity(n_idx_elems);
        for row in 0..s {
            let causal_end = *offset + row;
            for col in 0..sel_k {
                out.push(if col <= causal_end { col as i32 } else { -1 });
            }
        }
        out
    };

    let plan = PagePartitionPlan::build(&logical_indices, page_table)?;
    let num_passes = plan.num_passes();
    if num_passes == 1 {
        let outcome = page_table.ensure_pages_resident(plan.pass_pages(0))?;
        flush_evicted(&outcome.evicted, kv_pool, cold_store)?;
        load_faulted(&outcome.faulted, kv_pool, cold_store)?;
        let l2p = page_table.logical_to_phys_slice();
        for slot in &mut logical_indices {
            let t = *slot;
            if t >= 0 {
                let tok = t as u32;
                let lp = (tok >> PAGE_SHIFT) as usize;
                let pp = l2p.get(lp).copied().unwrap_or(-1);
                if pp >= 0 {
                    *slot = (((pp as u32) << PAGE_SHIFT) | (tok & PAGE_MASK)) as i32;
                }
            }
        }
        idx_buf.write_slice(&logical_indices)?;
        pipes.qsa_indexed_sdpa_q4_with_sel_k(
            batch,
            q_v,
            kv_pool.view(),
            in_proj_v,
            idx_buf.view(),
            attn_gated_v,
            qsa_p,
            sel_k,
        )?;
    } else {
        // Persist all dirty resident pages (including freshly written tail tokens) before
        // multi-pass eviction cycles across the hot pool.
        let dirty_pages = page_table.dirty_resident_pages();
        if !dirty_pages.is_empty() {
            if kv_pool.placement() == Placement::Host {
                let bytes = kv_pool.as_bytes()?;
                let mut batch_pages: Vec<(u32, &[u8])> = Vec::with_capacity(dirty_pages.len());
                for &(lp, pp) in &dirty_pages {
                    let off = (pp as usize).checked_mul(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool dirty page offset overflow".to_owned())
                    })?;
                    let end = off.checked_add(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool dirty page end overflow".to_owned())
                    })?;
                    let slice = bytes.get(off..end).ok_or_else(|| {
                        EngineError::InvalidInput(
                            "kv_pool dirty page slice out of bounds".to_owned(),
                        )
                    })?;
                    batch_pages.push((lp, slice));
                }
                cold_store.write_pages_batch(&batch_pages)?;
                for &(_, pp) in &dirty_pages {
                    page_table.mark_clean(pp);
                }
            } else {
                let mut stage = vec![0_u8; page_bytes];
                for (lp, pp) in dirty_pages {
                    let off = (pp as usize).checked_mul(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool dirty page offset overflow".to_owned())
                    })?;
                    ctx.read_device_bytes_at(kv_pool, off, &mut stage)?;
                    cold_store.write_page(lp, &stage)?;
                    page_table.mark_clean(pp);
                }
            }
        }
        let accum_bytes = (s as usize)
            .checked_mul(tc.num_attention_heads as usize)
            .and_then(|v| v.checked_mul(258))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidInput("q4_accum_buf size overflow".to_owned()))?;
        if q4_accum_buf
            .as_ref()
            .is_none_or(|b| b.len_bytes() < accum_bytes)
        {
            *q4_accum_buf = Some(ctx.alloc_buffer(accum_bytes, Placement::DeviceUntracked)?);
        }
        let accum_buf = q4_accum_buf
            .as_ref()
            .ok_or_else(|| EngineError::InvalidInput("missing q4_accum_buf".to_owned()))?;

        let mut pass_buf = vec![-1_i32; n_idx_elems];
        for pass_idx in 0..num_passes {
            page_table.unpin_all();
            let outcome = page_table.ensure_pages_resident(plan.pass_pages(pass_idx))?;
            flush_evicted(&outcome.evicted, kv_pool, cold_store)?;
            load_faulted(&outcome.faulted, kv_pool, cold_store)?;
            plan.fill_pass_remapped(
                &logical_indices,
                pass_idx as u16,
                page_table.logical_to_phys_slice(),
                &mut pass_buf,
            );
            idx_buf.write_slice(&pass_buf)?;
            let pass_flags =
                u32::from(pass_idx == 0) | (u32::from(pass_idx + 1 == num_passes) << 1);
            pipes.qsa_indexed_sdpa_q4_accum(
                batch,
                q_v,
                kv_pool.view(),
                in_proj_v,
                idx_buf.view(),
                accum_buf.view(),
                attn_gated_v,
                qsa_p,
                sel_k,
                pass_flags,
            )?;
            if pass_idx + 1 < num_passes {
                let step_batch = std::mem::replace(batch, ctx.begin_concurrent_batch(true)?);
                step_batch.commit_and_wait()?;
            }
        }
    }

    *offset = new_offset;
    batch.barrier()?;
    qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
    batch.barrier()?;
    Ok(())
}
