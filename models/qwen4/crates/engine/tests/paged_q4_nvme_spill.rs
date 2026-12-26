//! Phase 3 integration tests: 32× NVMe cold-page spill parity (`hot_tokens = 256`,
//! `kv_len = 8,192`) and real-GPU 1M-context (`1,048,576` tokens) `< 1 GiB` memory accounting +
//! zero temp-file leak verification (`clade:DES-458`).
#![forbid(unsafe_code)]

#[cfg(target_os = "macos")]
mod metal_tests {
    use anyhow::Result;
    use half::bf16;
    use qwen4_rs_conformance::support::bf16_buffer;
    use qwen4_rs_reference::Rng;
    use tensa_metal::MetalContext;
    use tensa_qwen4::engine::{
        DEFAULT_MAX_SPILL_BYTES, GdnStateDtype, LayerCache, ModelCache, NvmeColdStore, PAGE_MASK,
        PAGE_SHIFT, PAGE_TOKENS, PageTable, PagedKvConfig, QsaKvMode, TextConfig,
        default_spill_dir, partition_indices_by_hot_pages, q4_page_bytes,
    };
    use tensa_qwen4_backend::{
        Backend, CommandList, DeviceBuffer, IndexerParams, Placement, QsaParams, QsaRemapParams,
        Qwen4Kernels,
    };

    fn qwen4_35b_text_config() -> Result<TextConfig> {
        let mut layer_types = Vec::with_capacity(40);
        for i in 0..40 {
            layer_types.push(if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            });
        }
        let json = serde_json::json!({
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "layer_types": layer_types,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank_dim": 128,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_conv_kernel_size": 3,
            "ple_layer_ids": [1],
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0
            }
        });
        Ok(serde_json::from_value(json)?)
    }

    #[test]
    fn test_should_match_in_memory_q4_under_32x_nvme_spill_and_cleanup_temp_files() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;

        let (hq, hk, d) = (16_u32, 2_u32, 256_u32);
        let (idx_heads, idx_d, r, budget) = (4_u32, 128_u32, 4_u32, 2048_u32);
        let block_topk = budget / r;
        let sel_k_sparse = (block_topk + 1) * r;
        let max_ctx = 8_192_u32;
        let num_logical_pages = max_ctx / PAGE_TOKENS; // 128 pages
        let hot_pages_spill = 4_u32; // 256 hot tokens -> 32x spill ratio!
        let max_blocks = max_ctx / r + 2;
        let page_bytes = q4_page_bytes(hk, d).expect("page_bytes");
        assert_eq!(page_bytes, 40_960);

        let q_dim = hq * 2 * d;
        let kv_dim = hk * d;
        let idx_dim = (idx_heads + 1) * idx_d;
        let in_stride = q_dim + 2 * kv_dim + idx_dim;
        let k_off = q_dim;
        let v_off = q_dim + kv_dim;
        let idx_off = q_dim + 2 * kv_dim;
        let rotary_dim = 64_u32;
        let log_theta_inv = -2.0_f32 * 1_000_000.0_f32.log2() / (rotary_dim as f32);

        let mut rng = Rng::new(0x4E56_4D45);
        let q_norm = bf16_buffer(&ctx, &rng.normal(d as usize, 0.25))?;
        let k_norm = bf16_buffer(&ctx, &rng.normal(d as usize, 0.25))?;
        let idx_q_norm = bf16_buffer(&ctx, &rng.normal(idx_d as usize, 0.25))?;
        let idx_k_norm = bf16_buffer(&ctx, &rng.normal(idx_d as usize, 0.25))?;

        // Reference: all 128 pages resident in memory (zero spills).
        let kv_ref = ctx.alloc_zeroed_buffer(
            (num_logical_pages as usize) * page_bytes,
            Placement::DeviceUntracked,
        )?;
        let pk_ref =
            ctx.alloc_zeroed_buffer((r * idx_d) as usize * 2, Placement::DeviceUntracked)?;
        let bk_i8_ref =
            ctx.alloc_zeroed_buffer((max_blocks * idx_d) as usize, Placement::DeviceUntracked)?;
        let bk_sc_ref =
            ctx.alloc_zeroed_buffer((max_blocks as usize) * 2, Placement::DeviceUntracked)?;
        let mut pt_ref = PageTable::new(max_ctx, num_logical_pages)?;

        // Spilled NVMe cache: ONLY 4 physical hot pages (256 tokens) backed by NvmeColdStore!
        let mut kv_nvme =
            ctx.alloc_zeroed_buffer((hot_pages_spill as usize) * page_bytes, Placement::Host)?;
        let mut pt_nvme = PageTable::new(max_ctx, hot_pages_spill)?;
        let mut cold_store = NvmeColdStore::create_single(
            &default_spill_dir(),
            page_bytes,
            num_logical_pages,
            DEFAULT_MAX_SPILL_BYTES,
        )?;
        // Lazy spill file guarantee: zero files created on disk before first cold eviction!
        assert!(cold_store.spill_path().is_none());

        // Prefill 8,190 tokens in 192-token chunks (3 pages per chunk <= 4 hot pages),
        // spilling 124+ pages to NVMe, then run 2 sparse decode steps (8190 -> 8191 -> 8192).
        let mut offset = 0_u32;
        while offset < 8_190 {
            let s = (8_190 - offset).min(192);
            let proj = bf16_buffer(&ctx, &rng.normal((s * in_stride) as usize, 0.25))?;

            pt_ref.unpin_all();
            let (slots_ref, ev_ref) = pt_ref.prepare_write_slots(offset, s)?;
            assert!(ev_ref.is_empty());
            let slots_ref_buf = ctx.buffer_from_slice(&slots_ref)?;

            pt_nvme.unpin_all();
            let (slots_nvme, ev_nvme) = pt_nvme.prepare_write_slots(offset, s)?;
            if ev_nvme.iter().any(|e| e.dirty) {
                let bytes = kv_nvme.as_bytes()?;
                for ev in &ev_nvme {
                    if ev.dirty {
                        let off = (ev.phys_page as usize) * page_bytes;
                        cold_store.write_page(ev.logical_page, &bytes[off..off + page_bytes])?;
                    }
                }
            }
            let slots_nvme_buf = ctx.buffer_from_slice(&slots_nvme)?;

            let q_tmp = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::DeviceUntracked)?;
            let new_offset = offset + s;
            let n_blocks = new_offset / r;
            let qsa_ref = QsaParams {
                s,
                hq,
                hk,
                d,
                in_stride,
                k_off,
                v_off,
                rotary_dim,
                offset,
                max_ctx,
                eps: 1e-6,
                log_theta_inv,
                scale: (d as f32).sqrt().recip(),
            };
            let qsa_nvme = QsaParams {
                max_ctx: pt_nvme.hot_tokens(),
                ..qsa_ref
            };
            let idx_p = IndexerParams {
                s,
                in_stride,
                idx_off,
                n_heads: idx_heads,
                head_dim: idx_d,
                rotary_dim,
                r,
                prev_offset: offset,
                n_blocks,
                block_topk,
                eps: 1e-6,
                log_theta_inv,
                scale: (idx_d as f32).sqrt().recip(),
            };

            let mut b = ctx.begin_batch()?;
            pipes.qsa_indexer_update_q8(
                &mut b,
                proj.view(),
                idx_k_norm.view(),
                pk_ref.view(),
                bk_i8_ref.view(),
                bk_sc_ref.view(),
                idx_p,
            )?;
            pipes.qsa_qk_rope_kv_q4_paged(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_tmp.view(),
                kv_ref.view(),
                slots_ref_buf.view(),
                qsa_ref,
            )?;
            pipes.qsa_qk_rope_kv_q4_paged(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_tmp.view(),
                kv_nvme.view(),
                slots_nvme_buf.view(),
                qsa_nvme,
            )?;
            b.commit_and_wait()?;
            offset = new_offset;
        }
        assert!(pt_nvme.has_spilled());
        let spill_path = cold_store
            .spill_path()
            .expect("spill file lazily created on first eviction");
        assert!(spill_path.exists());
        assert!(
            cold_store.allocated_slots() >= 120,
            "expected >= 120 spilled cold pages, got {}",
            cold_store.allocated_slots()
        );

        // Now run 2 sparse decode steps (`s = 1` at offset = 8190 and 8191) and verify exact
        // parity between in-memory Q4 (`hot=8192`) and 32x NVMe-spilled multi-pass Q4 (`hot=256`).
        let accum_buf = ctx.alloc_buffer((hq as usize) * 258 * 4, Placement::DeviceUntracked)?;
        for decode_step in 0..2_u32 {
            let s = 1_u32;
            let proj = bf16_buffer(&ctx, &rng.normal((s * in_stride) as usize, 0.25))?;

            pt_ref.unpin_all();
            let (slots_ref, _) = pt_ref.prepare_write_slots(offset, s)?;
            let slots_ref_buf = ctx.buffer_from_slice(&slots_ref)?;
            let pt_ref_buf = ctx.buffer_from_slice(pt_ref.logical_to_phys_slice())?;

            pt_nvme.unpin_all();
            let (slots_nvme, ev_nvme) = pt_nvme.prepare_write_slots(offset, s)?;
            if ev_nvme.iter().any(|e| e.dirty) {
                let bytes = kv_nvme.as_bytes()?;
                for ev in &ev_nvme {
                    if ev.dirty {
                        let off = (ev.phys_page as usize) * page_bytes;
                        cold_store.write_page(ev.logical_page, &bytes[off..off + page_bytes])?;
                    }
                }
            }
            let slots_nvme_buf = ctx.buffer_from_slice(&slots_nvme)?;

            let q_buf = ctx.alloc_buffer((hq * d) as usize * 2, Placement::DeviceUntracked)?;
            let q_idx =
                ctx.alloc_buffer((idx_heads * idx_d) as usize * 2, Placement::DeviceUntracked)?;
            let scores = ctx.alloc_buffer((max_blocks as usize) * 4, Placement::DeviceUntracked)?;
            let tok_idx_logical = ctx.alloc_buffer((sel_k_sparse as usize) * 4, Placement::Host)?;
            let mut tok_idx_ref = ctx.alloc_buffer((sel_k_sparse as usize) * 4, Placement::Host)?;
            let mut tok_idx_pass =
                ctx.alloc_buffer((sel_k_sparse as usize) * 4, Placement::Host)?;
            let out_ref = ctx.alloc_buffer((hq * d) as usize * 2, Placement::Host)?;
            let out_nvme = ctx.alloc_buffer((hq * d) as usize * 2, Placement::Host)?;

            let new_offset = offset + s;
            let n_blocks = new_offset / r;
            let qsa_ref = QsaParams {
                s,
                hq,
                hk,
                d,
                in_stride,
                k_off,
                v_off,
                rotary_dim,
                offset,
                max_ctx,
                eps: 1e-6,
                log_theta_inv,
                scale: (d as f32).sqrt().recip(),
            };
            let qsa_nvme = QsaParams {
                max_ctx: pt_nvme.hot_tokens(),
                ..qsa_ref
            };
            let idx_p = IndexerParams {
                s,
                in_stride,
                idx_off,
                n_heads: idx_heads,
                head_dim: idx_d,
                rotary_dim,
                r,
                prev_offset: offset,
                n_blocks,
                block_topk,
                eps: 1e-6,
                log_theta_inv,
                scale: (idx_d as f32).sqrt().recip(),
            };

            // Stage 1: write new K/V into both caches + compute logical Top-512 indices.
            let mut b = ctx.begin_batch()?;
            pipes.qsa_indexer_update_q8(
                &mut b,
                proj.view(),
                idx_k_norm.view(),
                pk_ref.view(),
                bk_i8_ref.view(),
                bk_sc_ref.view(),
                idx_p,
            )?;
            pipes.qsa_qk_rope_kv_q4_paged(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf.view(),
                kv_ref.view(),
                slots_ref_buf.view(),
                qsa_ref,
            )?;
            pipes.qsa_qk_rope_kv_q4_paged(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf.view(),
                kv_nvme.view(),
                slots_nvme_buf.view(),
                qsa_nvme,
            )?;
            pipes.qsa_indexer_prep_q(
                &mut b,
                proj.view(),
                idx_q_norm.view(),
                q_idx.view(),
                idx_p,
            )?;
            b.barrier()?;
            pipes.qsa_indexer_score_q8(
                &mut b,
                q_idx.view(),
                bk_i8_ref.view(),
                bk_sc_ref.view(),
                scores.view(),
                idx_p,
            )?;
            b.barrier()?;
            pipes.qsa_indexer_topk(&mut b, scores.view(), tok_idx_logical.view(), idx_p)?;
            b.commit_and_wait()?;

            // Reference in-memory 1-pass Q4 SDPA
            let logical = tok_idx_logical.to_vec::<i32>()?;
            tok_idx_ref.write_slice(&logical)?;
            let mut b_ref = ctx.begin_batch()?;
            pipes.qsa_remap_tok_indices(
                &mut b_ref,
                tok_idx_ref.view(),
                pt_ref_buf.view(),
                QsaRemapParams {
                    n_elems: sel_k_sparse,
                    num_logical_pages,
                    page_shift: PAGE_SHIFT,
                    page_mask: PAGE_MASK,
                },
            )?;
            b_ref.barrier()?;
            pipes.qsa_indexed_sdpa_q4_only(
                &mut b_ref,
                q_buf.view(),
                kv_ref.view(),
                proj.view(),
                tok_idx_ref.view(),
                out_ref.view(),
                qsa_ref,
                idx_p,
            )?;
            b_ref.commit_and_wait()?;

            // 32x NVMe-spilled multi-pass online-softmax Q4 SDPA
            let dirty = pt_nvme.dirty_resident_pages();
            if !dirty.is_empty() {
                let bytes = kv_nvme.as_bytes()?;
                for (lp, pp) in dirty {
                    let off = (pp as usize) * page_bytes;
                    cold_store.write_page(lp, &bytes[off..off + page_bytes])?;
                    pt_nvme.mark_clean(pp);
                }
            }
            let mut passes = partition_indices_by_hot_pages(&logical, pt_nvme.hot_pages() as usize);
            assert!(
                passes.len() >= 10,
                "expected heavy multi-pass NVMe paging (>= 10 passes), got {}",
                passes.len()
            );
            let num_passes = passes.len();
            for (p_idx, pass_indices) in passes.iter_mut().enumerate() {
                pt_nvme.unpin_all();
                let outcome = pt_nvme.remap_token_indices(pass_indices)?;
                if outcome.evicted.iter().any(|e| e.dirty) {
                    let bytes = kv_nvme.as_bytes()?;
                    for ev in &outcome.evicted {
                        if ev.dirty {
                            let off = (ev.phys_page as usize) * page_bytes;
                            cold_store
                                .write_page(ev.logical_page, &bytes[off..off + page_bytes])?;
                        }
                    }
                }
                if !outcome.faulted.is_empty() {
                    let bytes = kv_nvme.as_mut_bytes()?;
                    for flt in &outcome.faulted {
                        let off = (flt.phys_page as usize) * page_bytes;
                        cold_store
                            .read_page(flt.logical_page, &mut bytes[off..off + page_bytes])?;
                    }
                }
                tok_idx_pass.write_slice(pass_indices)?;
                let pass_flags = u32::from(p_idx == 0) | (u32::from(p_idx + 1 == num_passes) << 1);
                let mut bp = ctx.begin_batch()?;
                pipes.qsa_indexed_sdpa_q4_accum(
                    &mut bp,
                    q_buf.view(),
                    kv_nvme.view(),
                    proj.view(),
                    tok_idx_pass.view(),
                    accum_buf.view(),
                    out_nvme.view(),
                    qsa_nvme,
                    sel_k_sparse,
                    pass_flags,
                )?;
                bp.commit_and_wait()?;
            }

            let r_bits = out_ref.to_vec::<u16>()?;
            let n_bits = out_nvme.to_vec::<u16>()?;
            let mut max_err = 0.0_f32;
            let mut sum_sq = 0.0_f64;
            for (&rb, &nb) in r_bits.iter().zip(n_bits.iter()) {
                let err = (bf16::from_bits(rb).to_f32() - bf16::from_bits(nb).to_f32()).abs();
                max_err = max_err.max(err);
                sum_sq += f64::from(err) * f64::from(err);
            }
            let rms_err = (sum_sq / (r_bits.len() as f64)).sqrt();
            assert!(
                max_err <= 2e-3 && rms_err <= 5e-4,
                "32x NVMe spilled Q4 diverged from in-memory Q4 at decode step {decode_step}: \
                 max_err={max_err}, rms_err={rms_err:.6}"
            );

            offset = new_offset;
        }

        // Drop cold store and assert zero temp file leaks!
        drop(cold_store);
        assert!(
            !spill_path.exists(),
            "NVMe spill file leaked after drop: {}",
            spill_path.display()
        );
        Ok(())
    }

    #[test]
    fn test_should_allocate_1m_context_paged_q4_nvme_cache_under_1_gib_on_gpu() -> Result<()> {
        let ctx = MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        let cfg = qwen4_35b_text_config()?;
        let paged_cfg = PagedKvConfig::new(1_048_576, 256, QsaKvMode::PagedQ4Nvme)?;
        let cache = ModelCache::new_paged(&ctx, &cfg, &paged_cfg, 0, GdnStateDtype::Fp16)?;

        // Lazy spill file guarantee: allocating a 1M PagedQ4Nvme cache creates ZERO files on disk
        // until an eviction actually occurs!
        let initial_spill_path = cache.layers.iter().find_map(|l| match l {
            LayerCache::QsaPagedQ4 {
                cold_store: Some(cs),
                ..
            } => cs.spill_path(),
            _ => None,
        });
        assert!(
            initial_spill_path.is_none(),
            "1M PagedQ4Nvme allocation must not create spill files before first eviction"
        );

        let mem_bytes = cache.memory_bytes();
        // 30 GDN (Fp16) + 10 QSA (256 hot pages * 40 KiB + 262,144 INT8 block_keys + page tables)
        // must remain strictly below 1 GiB (actual ~480 MiB).
        assert!(
            mem_bytes < 600 * 1024 * 1024,
            "1M PagedQ4Nvme ModelCache allocated {mem_bytes} bytes (expected < 600 MiB < 1 GiB)"
        );

        // CoW fork (`clone_on_gpu`) before any spill still creates zero disk files; writing a page
        // lazily creates ONE shared file, which survives until BOTH parent and fork drop!
        let mut cache = cache;
        let forked = cache.clone_on_gpu(&ctx, &pipes, &cfg, 0)?;
        if let Some(LayerCache::QsaPagedQ4 {
            cold_store: Some(cs),
            page_bytes,
            ..
        }) = cache
            .layers
            .iter_mut()
            .find(|l| matches!(l, LayerCache::QsaPagedQ4 { .. }))
        {
            cs.write_page(0, &vec![0x5A_u8; *page_bytes])?;
        }
        let spill_path = cache
            .layers
            .iter()
            .find_map(|l| match l {
                LayerCache::QsaPagedQ4 {
                    cold_store: Some(cs),
                    ..
                } => cs.spill_path(),
                _ => None,
            })
            .expect("spill file created lazily on first write");
        assert!(spill_path.exists());
        let fork_spill_path = forked
            .layers
            .iter()
            .find_map(|l| match l {
                LayerCache::QsaPagedQ4 {
                    cold_store: Some(cs),
                    ..
                } => cs.spill_path(),
                _ => None,
            })
            .expect("fork shares lazily created cold store");
        assert_eq!(fork_spill_path, spill_path);

        drop(cache);
        assert!(spill_path.exists(), "spill file must remain alive for fork");
        drop(forked);
        assert!(
            !spill_path.exists(),
            "spill file leaked after both parent and fork dropped"
        );
        Ok(())
    }
}
