//! End-to-end GPU integration tests for persistent NVMe KV snapshots (`snapshot.rs`):
//! - `PagedQ4Nvme` save -> drop -> load roundtrip (zero-copy APFS/Linux CoW spill export, read-only
//!   base mount, lazy CoW overlay immutability, warm-tail preload, `tokens.bin` roundtrip).
//! - `ContiguousBf16` save -> drop -> load lossless roundtrip.
//! - Integrity (`BLAKE3` tamper rejection), fingerprint mismatch rejection, overwrite, list,
//!   delete.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_tests {
    use std::path::PathBuf;

    use anyhow::{Context, Result, bail};
    use tensa_qwen4::engine::{
        GdnStateDtype, LayerCache, ModelCache, ModelFingerprint, PAGE_TOKENS, PagedKvConfig,
        QsaKvMode, TextConfig, delete_cache_snapshot, list_cache_snapshots, load_cache_snapshot,
        save_cache_snapshot,
    };
    use tensa_qwen4_backend::{Backend, DeviceBuffer};

    fn tiny_qwen4_text_config() -> TextConfig {
        serde_json::from_value(serde_json::json!({
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ],
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "hc_count": 4,
            "hc_lowrank_dim": 32,
            "ple_conv_kernel_size": 3,
            "ple_layer_ids": [1],
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0
            }
        }))
        .unwrap_or_else(|e| panic!("invalid tiny TextConfig json: {e}"))
    }

    fn unique_test_dir(tag: &str) -> Result<PathBuf> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "tensa-kv-snap-{tag}-{}-{nanos:x}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn test_should_roundtrip_paged_q4_nvme_snapshot_enforce_integrity_and_isolate_overlay()
    -> Result<()> {
        let ctx = tensa_metal::MetalContext::new()?;
        let tc = tiny_qwen4_text_config();
        let root = unique_test_dir("paged")?;
        let snap_root = root.join("snapshots");
        let spill_dir = root.join("spill");
        let fp = ModelFingerprint::compute(&tc, &root, "dense=native|ple=native|lm=native");

        let pcfg =
            PagedKvConfig::new(2048, 4, QsaKvMode::PagedQ4Nvme)?.with_spill_dir(spill_dir.clone());
        let mut cache = ModelCache::new_paged(&ctx, &tc, &pcfg, 2, GdnStateDtype::Int8PerRow)?;
        cache.mtp_layer = Some(cache.new_mtp_layer(&ctx, &tc)?);

        // Populate deterministic patterns across GDN state, QSA INT8 block_keys, and 8 Q4 pages
        // (4 cold pages spilled to NVMe + 4 hot resident pages in `kv_pool`).
        let mut expected_gdn_rec = Vec::new();
        let mut expected_qsa_bk = Vec::new();
        let mut expected_pages: Vec<Vec<u8>> = Vec::new();
        let offset_toks: u32 = 8 * PAGE_TOKENS; // 512 tokens -> 8 pages > hot_pages(4)

        for (li, layer) in cache.layers.iter_mut().enumerate() {
            match layer {
                LayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ..
                } => {
                    *conv_active = 1;
                    let cs_bytes = vec![((li * 13 + 7) & 0xFF) as u8; conv_state[1].len_bytes()];
                    ctx.write_device_bytes_at(&mut conv_state[1], 0, &cs_bytes)?;
                    let rec_bytes: Vec<u8> = (0..recurrent_state.len_bytes())
                        .map(|i| ((i + li * 37) & 0xFF) as u8)
                        .collect();
                    ctx.write_device_bytes_at(recurrent_state, 0, &rec_bytes)?;
                    if li == 0 {
                        expected_gdn_rec = rec_bytes;
                    }
                }
                LayerCache::QsaPagedQ4 {
                    kv_pool,
                    page_bytes,
                    block_keys_i8,
                    block_scales,
                    page_table,
                    cold_store: Some(cs),
                    offset,
                    ..
                } => {
                    let pb = *page_bytes;
                    // Spill pages 0..4 cold, keep pages 4..8 dirty resident in hot pool!
                    for lp in 0..8_u32 {
                        let page: Vec<u8> = (0..pb)
                            .map(|i| ((i.wrapping_mul(17) + (lp as usize) * 53) & 0xFF) as u8)
                            .collect();
                        if lp < 4 {
                            cs.write_page(lp, &page)?;
                        } else {
                            let (_, _) =
                                page_table.prepare_write_slots(lp * PAGE_TOKENS, PAGE_TOKENS)?;
                            let pp = page_table.logical_to_phys_slice()[lp as usize] as usize;
                            ctx.write_device_bytes_at(kv_pool, pp * pb, &page)?;
                        }
                        expected_pages.push(page);
                    }
                    let cur_blocks = (offset_toks / tc.indexer_compress_ratio) as usize;
                    let bk: Vec<u8> = (0..cur_blocks * (tc.indexer_head_dim as usize))
                        .map(|i| ((i * 29 + 3) & 0x7F) as u8)
                        .collect();
                    ctx.write_device_bytes_at(block_keys_i8, 0, &bk)?;
                    let sc = vec![0x3C_u8; cur_blocks * 2];
                    ctx.write_device_bytes_at(block_scales, 0, &sc)?;
                    expected_qsa_bk = bk;
                    *offset = offset_toks;
                }
                _ => {}
            }
        }
        cache.processed_tokens = offset_toks;
        cache.rope_delta = -192;
        cache.pending_pos_0 = [3, 11, 7];
        cache.pending_pos_0_block = Some(offset_toks / tc.indexer_compress_ratio);
        cache.mtp_pending_pos_0 = [2, 9, 5];
        cache.mtp_pending_pos_0_block =
            Some(offset_toks.saturating_sub(1) / tc.indexer_compress_ratio);
        let prompt_tokens: Vec<u32> = (100..100 + offset_toks).collect();

        // 1. Save snapshot atomically.
        let saved = save_cache_snapshot(
            &ctx,
            &tc,
            &fp,
            &mut cache,
            2,
            &prompt_tokens,
            &snap_root,
            "repo-main_v1",
            false,
        )?;
        assert_eq!(saved.name, "repo-main_v1");
        assert_eq!(saved.processed_tokens, offset_toks);
        assert_eq!(saved.kv_mode, "PagedQ4Nvme");
        assert_eq!(saved.token_ids_len, offset_toks as usize);
        assert!(saved.spill_file_bytes >= 8 * 40_960);

        // Reject duplicate save when overwrite == false.
        assert!(
            save_cache_snapshot(
                &ctx,
                &tc,
                &fp,
                &mut cache,
                2,
                &prompt_tokens,
                &snap_root,
                "repo-main_v1",
                false,
            )
            .is_err()
        );

        // Drop original cache completely (deletes original session's temp spill file!).
        drop(cache);

        // 2. List snapshots -> verify metadata & compatibility.
        let listed = list_cache_snapshots(&snap_root, Some(&fp))?;
        assert_eq!(listed.len(), 1);
        assert!(listed[0].compatible);

        // 3. Load snapshot from disk into a fresh GPU ModelCache!
        let mut loaded = load_cache_snapshot(
            &ctx,
            &tc,
            &fp,
            &snap_root,
            "repo-main_v1",
            Some(&spill_dir),
            None,
        )?;
        assert_eq!(loaded.cache.processed_tokens, offset_toks);
        assert_eq!(loaded.token_ids, prompt_tokens);

        // Verify GDN recurrent state restored bit-for-bit.
        if let LayerCache::DeltaNet {
            recurrent_state, ..
        } = &loaded.cache.layers[0]
        {
            let mut got = vec![0_u8; recurrent_state.len_bytes()];
            ctx.read_device_bytes_at(recurrent_state, 0, &mut got)?;
            assert_eq!(got, expected_gdn_rec);
        } else {
            bail!("layer 0 should be DeltaNet");
        }

        // Verify QSA INT8 block_keys + all 8 cold/hot pages + read-only CoW isolation!
        if let LayerCache::QsaPagedQ4 {
            block_keys_i8,
            page_bytes,
            page_table,
            cold_store: Some(cs),
            offset,
            ..
        } = &mut loaded.cache.layers[3]
        {
            assert_eq!(*offset, offset_toks);
            assert!(
                page_table.has_spilled(),
                "8 pages > 4 hot must mark spilled"
            );
            assert!(
                cs.spill_path().is_none(),
                "loading a read-only snapshot must NOT create any overlay temp file yet"
            );
            let mut got_bk = vec![0_u8; expected_qsa_bk.len()];
            ctx.read_device_bytes_at(block_keys_i8, 0, &mut got_bk)?;
            assert_eq!(got_bk, expected_qsa_bk);

            let mut page_buf = vec![0_u8; *page_bytes];
            for (lp, exp) in expected_pages.iter().enumerate() {
                cs.read_page(lp as u32, &mut page_buf)?;
                assert_eq!(&page_buf, exp, "cold page {lp} mismatch after reload");
            }

            // Mutating page 0 on loaded cache goes to overlay without touching saved snapshot!
            let mutated = vec![0xEE_u8; *page_bytes];
            cs.write_page(0, &mutated)?;
            assert!(cs.spill_path().is_some());
        } else {
            bail!("layer 3 should be QsaPagedQ4");
        }
        drop(loaded);

        // Reload again and prove page 0 in the persisted snapshot is STILL original!
        let reloaded = load_cache_snapshot(
            &ctx,
            &tc,
            &fp,
            &snap_root,
            "repo-main_v1",
            Some(&spill_dir),
            None,
        )?;
        if let LayerCache::QsaPagedQ4 {
            page_bytes,
            cold_store: Some(cs),
            ..
        } = &reloaded.cache.layers[3]
        {
            let mut page_buf = vec![0_u8; *page_bytes];
            cs.read_page(0, &mut page_buf)?;
            assert_eq!(page_buf, expected_pages[0]);
        }
        drop(reloaded);

        // 4. Reject mismatched fingerprint.
        let mut wrong_fp = fp.clone();
        wrong_fp.checkpoint_blake3 = "deadbeef".to_owned();
        assert!(
            load_cache_snapshot(
                &ctx,
                &tc,
                &wrong_fp,
                &snap_root,
                "repo-main_v1",
                Some(&spill_dir),
                None,
            )
            .is_err()
        );

        // 5. Reject tampered state.bin via BLAKE3 checksum!
        let state_bin = snap_root.join("repo-main_v1").join("state.bin");
        let mut raw = std::fs::read(&state_bin).context("read state.bin")?;
        if let Some(last) = raw.last_mut() {
            *last ^= 0xFF;
        }
        std::fs::write(&state_bin, &raw)?;
        assert!(
            load_cache_snapshot(
                &ctx,
                &tc,
                &fp,
                &snap_root,
                "repo-main_v1",
                Some(&spill_dir),
                None,
            )
            .is_err()
        );

        // 6. Delete snapshot cleanly.
        assert!(delete_cache_snapshot(&snap_root, "repo-main_v1")?);
        assert!(!delete_cache_snapshot(&snap_root, "repo-main_v1")?);
        assert!(list_cache_snapshots(&snap_root, Some(&fp))?.is_empty());

        let _ = std::fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn test_should_roundtrip_contiguous_bf16_snapshot_losslessly() -> Result<()> {
        let ctx = tensa_metal::MetalContext::new()?;
        let tc = tiny_qwen4_text_config();
        let root = unique_test_dir("contig")?;
        let snap_root = root.join("snapshots");
        let fp = ModelFingerprint::compute(&tc, &root, "dense=native");

        let mut cache = ModelCache::new_with_gdn_dtype(&ctx, &tc, 512, 2, GdnStateDtype::Fp16)?;
        let offset_toks: u32 = 48;
        let mut expected_k_head0 = Vec::new();
        if let LayerCache::Qsa {
            k_cache,
            v_cache,
            block_keys,
            offset,
            ..
        } = &mut cache.layers[3]
        {
            let active_bytes = (offset_toks as usize) * (tc.head_dim as usize) * 2;
            expected_k_head0 = (0..active_bytes)
                .map(|i| ((i * 7 + 1) & 0xFF) as u8)
                .collect();
            ctx.write_device_bytes_at(k_cache, 0, &expected_k_head0)?;
            ctx.write_device_bytes_at(v_cache, 0, &expected_k_head0)?;
            let cur_blocks = (offset_toks / tc.indexer_compress_ratio) as usize;
            let bk = vec![0x42_u8; cur_blocks * (tc.indexer_head_dim as usize) * 2];
            ctx.write_device_bytes_at(block_keys, 0, &bk)?;
            *offset = offset_toks;
        }
        cache.processed_tokens = offset_toks;
        cache.rope_delta = -192;
        cache.pending_pos_0 = [3, 11, 7];
        cache.pending_pos_0_block = Some(offset_toks / tc.indexer_compress_ratio);
        cache.mtp_pending_pos_0 = [2, 9, 5];
        cache.mtp_pending_pos_0_block =
            Some(offset_toks.saturating_sub(1) / tc.indexer_compress_ratio);

        let saved = save_cache_snapshot(
            &ctx,
            &tc,
            &fp,
            &mut cache,
            2,
            &[1, 2, 3],
            &snap_root,
            "contig-snap",
            true,
        )?;
        assert_eq!(saved.kv_mode, "ContiguousBf16");
        assert_eq!(saved.spill_file_bytes, 0);
        drop(cache);

        let loaded = load_cache_snapshot(&ctx, &tc, &fp, &snap_root, "contig-snap", None, None)?;
        assert_eq!(loaded.cache.processed_tokens, offset_toks);
        assert_eq!(loaded.cache.rope_delta, -192);
        assert_eq!(loaded.cache.pending_pos_0, [3, 11, 7]);
        assert_eq!(
            loaded.cache.pending_pos_0_block,
            Some(offset_toks / tc.indexer_compress_ratio)
        );
        assert_eq!(loaded.cache.mtp_pending_pos_0, [2, 9, 5]);
        assert_eq!(
            loaded.cache.mtp_pending_pos_0_block,
            Some(offset_toks.saturating_sub(1) / tc.indexer_compress_ratio)
        );
        assert_eq!(loaded.token_ids, vec![1, 2, 3]);
        if let LayerCache::Qsa {
            k_cache, offset, ..
        } = &loaded.cache.layers[3]
        {
            assert_eq!(*offset, offset_toks);
            let mut got = vec![0_u8; expected_k_head0.len()];
            ctx.read_device_bytes_at(k_cache, 0, &mut got)?;
            assert_eq!(got, expected_k_head0);
        } else {
            bail!("layer 3 should be ContiguousBf16 Qsa");
        }

        let _ = std::fs::remove_dir_all(&root);
        Ok(())
    }
}
