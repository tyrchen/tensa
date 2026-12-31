#[cfg(unix)]
use std::os::unix::fs::DirBuilderExt;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::Ordering,
    time::{SystemTime, UNIX_EPOCH},
};

use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer};

use super::{
    HashingWriter, MANIFEST_FILENAME, ModelFingerprint, QsaLayerSnapshotMeta,
    SNAPSHOT_SCHEMA_VERSION, SPILL_FILENAME, STAGING_SEQ, STATE_BIN_FILENAME, STATE_BIN_MAGIC,
    SavedSnapshotInfo, SnapshotManifest, TOKENS_BIN_FILENAME, ensure_canonical_root,
    flush_all_resident_to_cold, gdn_dtype_to_str, load::dir_total_bytes, open_private_write,
    validate_snapshot_name,
};
use crate::engine::{
    cache::{LayerCache, ModelCache},
    config::TextConfig,
    error::{EngineError, Result},
    nvme_store::NvmeColdStore,
    paged_kv::PAGE_TOKENS,
};

/// Persists `cache` atomically to `<snapshot_root>/<name>/`.
///
/// For `PagedQ4Nvme` caches, flushes all dirty hot pages to the cold store and exports
/// `kv_pages.spill` via zero-copy CoW clone (`fclonefileat` on APFS / `copy_file_range` on Linux)
/// when possible, or compact sequential merge otherwise.
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] / [`EngineError::InvalidConfig`] on invalid name,
/// existing snapshot when `overwrite == false`, unsupported KV mode, or IO/GPU error.
#[allow(clippy::too_many_arguments)]
pub fn save_cache_snapshot<B: Backend>(
    ctx: &B,
    tc: &TextConfig,
    fingerprint: &ModelFingerprint,
    cache: &mut ModelCache<B>,
    eos_token_id: i32,
    token_ids: &[u32],
    snapshot_root: &Path,
    name: &str,
    overwrite: bool,
) -> Result<SavedSnapshotInfo> {
    validate_snapshot_name(name)?;
    let canonical_root = ensure_canonical_root(snapshot_root)?;
    let final_dir = canonical_root.join(name);
    if final_dir.exists() && !overwrite {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` already exists (pass `overwrite: true` to replace it)"
        )));
    }

    // Ensure all prior GPU work writing to `cache` has finished before reading buffers.
    ctx.begin_concurrent_batch(true)?.commit_and_wait()?;

    // Validate uniform KV mode across QSA layers (`ContiguousBf16` or `PagedQ4Nvme`).
    let is_paged_nvme = cache.is_paged();
    let mut page_bytes = 0_usize;
    let mut hot_pages = 0_u32;
    for l in &cache.layers {
        match l {
            LayerCache::Qsa { .. } if !is_paged_nvme => {}
            LayerCache::QsaPagedQ4 {
                cold_store: Some(_),
                page_bytes: pb,
                page_table,
                ..
            } if is_paged_nvme => {
                page_bytes = *pb;
                hot_pages = page_table.hot_pages();
            }
            LayerCache::DeltaNet { .. } => {}
            _ => {
                return Err(EngineError::InvalidInput(
                    "persistent KV snapshots support `ContiguousBf16` and `PagedQ4Nvme` caches"
                        .to_owned(),
                ));
            }
        }
    }

    // Flush any hot pages in `kv_pool` to `cold_store` before exporting `kv_pages.spill`.
    if is_paged_nvme {
        for layer in &mut cache.layers {
            flush_all_resident_to_cold(ctx, layer)?;
        }
        if let Some(mtp_l) = cache.mtp_layer.as_mut() {
            flush_all_resident_to_cold(ctx, mtp_l)?;
        }
    }

    // Create private hidden staging directory inside `canonical_root` (same filesystem -> atomic
    // `rename` + APFS zero-copy clone when `spill_dir` shares the volume).
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_dir = canonical_root.join(format!(".staging-{name}-{}-{seq}", std::process::id()));
    #[cfg(unix)]
    {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&staging_dir)
            .map_err(|e| {
                EngineError::InvalidInput(format!(
                    "failed to create staging dir {}: {e}",
                    staging_dir.display()
                ))
            })?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(&staging_dir).map_err(|e| {
            EngineError::InvalidInput(format!(
                "failed to create staging dir {}: {e}",
                staging_dir.display()
            ))
        })?;
    }

    // Ensure staging directory is cleaned up if any step below fails.
    let write_result = (|| -> Result<SnapshotManifest> {
        let spill_dst = staging_dir.join(SPILL_FILENAME);
        let mut qsa_layers_meta: Vec<QsaLayerSnapshotMeta> = Vec::new();
        let mut spill_total_slots = 0_u64;
        let mut spill_file_bytes = 0_u64;

        let r = tc.indexer_compress_ratio.max(1);
        if is_paged_nvme {
            let mut stores: Vec<&NvmeColdStore> = Vec::new();
            let mut meta_stubs: Vec<(Option<usize>, u32, u32)> = Vec::new();
            for (li, l) in cache.layers.iter().enumerate() {
                if let LayerCache::QsaPagedQ4 {
                    cold_store: Some(cs),
                    offset,
                    ..
                } = l
                {
                    stores.push(cs);
                    meta_stubs.push((Some(li), *offset, *offset / r));
                }
            }
            if let Some(LayerCache::QsaPagedQ4 {
                cold_store: Some(cs),
                offset,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                stores.push(cs);
                meta_stubs.push((None, *offset, *offset / r));
            }
            let (total_slots, slot_maps) =
                NvmeColdStore::export_session_spill_file(&stores, &spill_dst)?;
            spill_total_slots = total_slots;
            spill_file_bytes = total_slots.saturating_mul(page_bytes as u64);
            for ((layer_index, offset, cur_blocks), spill_slots) in
                meta_stubs.into_iter().zip(slot_maps)
            {
                qsa_layers_meta.push(QsaLayerSnapshotMeta {
                    layer_index,
                    offset,
                    cur_blocks,
                    spill_slots,
                });
            }
        } else {
            for (li, l) in cache.layers.iter().enumerate() {
                if let LayerCache::Qsa { offset, .. } = l {
                    qsa_layers_meta.push(QsaLayerSnapshotMeta {
                        layer_index: Some(li),
                        offset: *offset,
                        cur_blocks: *offset / r,
                        spill_slots: Vec::new(),
                    });
                }
            }
            if let Some(LayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_ref() {
                qsa_layers_meta.push(QsaLayerSnapshotMeta {
                    layer_index: None,
                    offset: *offset,
                    cur_blocks: *offset / r,
                    spill_slots: Vec::new(),
                });
            }
        }

        // Write `state.bin` sequentially with streaming BLAKE3 checksum.
        let state_path = staging_dir.join(STATE_BIN_FILENAME);
        let state_file = open_private_write(&state_path)?;
        let mut hw = HashingWriter::new(BufWriter::with_capacity(1024 * 1024, state_file));
        let mut stage = Vec::new();
        hw.write_all_hashed(STATE_BIN_MAGIC)?;
        hw.write_all_hashed(&SNAPSHOT_SCHEMA_VERSION.to_le_bytes())?;

        let hk = tc.num_key_value_heads as usize;
        let hd = tc.head_dim as usize;
        let idx_d = tc.indexer_head_dim as usize;

        let write_qsa_layer = |hw: &mut HashingWriter<BufWriter<File>>,
                               layer: &LayerCache<B>,
                               stage: &mut Vec<u8>|
         -> Result<()> {
            match layer {
                LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    max_ctx,
                    offset,
                } => {
                    hw.write_section(ctx, pending_k, 0, pending_k.len_bytes(), stage)?;
                    let active_row_bytes = (*offset as usize) * hd * 2;
                    let head_stride_bytes = (*max_ctx as usize) * hd * 2;
                    for h in 0..hk {
                        let off = h * head_stride_bytes;
                        hw.write_section(ctx, k_cache, off, active_row_bytes, stage)?;
                        hw.write_section(ctx, v_cache, off, active_row_bytes, stage)?;
                    }
                    let cur_blocks = (*offset / r) as usize;
                    hw.write_section(ctx, block_keys, 0, cur_blocks * idx_d * 2, stage)?;
                    Ok(())
                }
                LayerCache::QsaPagedQ4 {
                    pending_k,
                    block_keys_i8,
                    block_scales,
                    offset,
                    ..
                } => {
                    hw.write_section(ctx, pending_k, 0, pending_k.len_bytes(), stage)?;
                    let cur_blocks = (*offset / r) as usize;
                    hw.write_section(ctx, block_keys_i8, 0, cur_blocks * idx_d, stage)?;
                    hw.write_section(ctx, block_scales, 0, cur_blocks * 2, stage)?;
                    Ok(())
                }
                LayerCache::DeltaNet { .. }
                | LayerCache::QsaPaged { .. }
                | LayerCache::QsaFrozenQ8 { .. } => Err(EngineError::InvalidInput(
                    "unexpected layer cache variant during QSA snapshot save".to_owned(),
                )),
            }
        };

        for layer in &cache.layers {
            match layer {
                LayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                } => {
                    let cs = &conv_state[*conv_active];
                    hw.write_section(ctx, cs, 0, cs.len_bytes(), &mut stage)?;
                    hw.write_section(
                        ctx,
                        recurrent_state,
                        0,
                        recurrent_state.len_bytes(),
                        &mut stage,
                    )?;
                    if let Some(pcs) = ple_conv_state {
                        let p = &pcs[*ple_active];
                        hw.write_section(ctx, p, 0, p.len_bytes(), &mut stage)?;
                    }
                    if let Some(pnt) = ple_ngram_tail {
                        let t = &pnt[*ple_active];
                        hw.write_section(ctx, t, 0, t.len_bytes(), &mut stage)?;
                    }
                }
                qsa => write_qsa_layer(&mut hw, qsa, &mut stage)?,
            }
        }
        if let Some(mtp_l) = cache.mtp_layer.as_ref() {
            write_qsa_layer(&mut hw, mtp_l, &mut stage)?;
        }
        if let Some(last_h) = cache.last_h.as_ref() {
            hw.write_section(ctx, last_h, 0, last_h.len_bytes(), &mut stage)?;
        }
        hw.inner
            .flush()
            .map_err(|e| EngineError::InvalidInput(format!("flush state.bin failed: {e}")))?;
        let state_file = hw.inner.into_inner().map_err(|e| {
            EngineError::InvalidInput(format!("finalize state.bin writer failed: {e}"))
        })?;
        state_file
            .sync_all()
            .map_err(|e| EngineError::InvalidInput(format!("fsync state.bin failed: {e}")))?;
        let state_bin_bytes = hw.bytes_written;
        let state_bin_blake3 = hw.hasher.finalize().to_hex().to_string();

        // Optional `tokens.bin` for exact prefix cache & continuation restoration.
        let tokens_bin_blake3 = if token_ids.is_empty() {
            None
        } else {
            let tok_path = staging_dir.join(TOKENS_BIN_FILENAME);
            let tok_file = open_private_write(&tok_path)?;
            let mut tw = HashingWriter::new(BufWriter::new(tok_file));
            for &id in token_ids {
                tw.write_all_hashed(&id.to_le_bytes())?;
            }
            tw.inner
                .flush()
                .map_err(|e| EngineError::InvalidInput(format!("flush tokens.bin failed: {e}")))?;
            let f = tw.inner.into_inner().map_err(|e| {
                EngineError::InvalidInput(format!("finalize tokens.bin failed: {e}"))
            })?;
            f.sync_all()
                .map_err(|e| EngineError::InvalidInput(format!("fsync tokens.bin failed: {e}")))?;
            Some(tw.hasher.finalize().to_hex().to_string())
        };

        let created_at_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let manifest = SnapshotManifest {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            name: name.to_owned(),
            created_at_unix_secs,
            fingerprint: fingerprint.clone(),
            processed_tokens: cache.processed_tokens,
            rope_delta: cache.rope_delta,
            pending_pos_0: cache.pending_pos_0,
            pending_pos_0_block: cache.pending_pos_0_block,
            mtp_pending_pos_0: cache.mtp_pending_pos_0,
            mtp_pending_pos_0_block: cache.mtp_pending_pos_0_block,
            max_ctx: cache.max_ctx,
            eos_token_id,
            gdn_state_dtype: gdn_dtype_to_str(cache.gdn_state_dtype).to_owned(),
            kv_mode: if is_paged_nvme {
                "PagedQ4Nvme".to_owned()
            } else {
                "ContiguousBf16".to_owned()
            },
            page_tokens: PAGE_TOKENS,
            page_bytes,
            hot_pages,
            state_bin_bytes,
            state_bin_blake3,
            spill_file_bytes,
            spill_total_slots,
            token_ids_len: token_ids.len(),
            tokens_bin_blake3,
            has_mtp_layer: cache.mtp_layer.is_some(),
            has_last_h: cache.last_h.is_some(),
            qsa_layers: qsa_layers_meta,
        };

        let manifest_path = staging_dir.join(MANIFEST_FILENAME);
        let manifest_json = serde_json::to_vec_pretty(&manifest).map_err(|e| {
            EngineError::InvalidInput(format!("failed to serialize snapshot manifest: {e}"))
        })?;
        let mut mf = open_private_write(&manifest_path)?;
        mf.write_all(&manifest_json)
            .map_err(|e| EngineError::InvalidInput(format!("write manifest.json failed: {e}")))?;
        mf.sync_all()
            .map_err(|e| EngineError::InvalidInput(format!("fsync manifest.json failed: {e}")))?;

        Ok(manifest)
    })();

    let manifest = match write_result {
        Ok(m) => m,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(e);
        }
    };

    // Atomically swap staging directory into `<root>/<name>` (handling overwrite safely).
    let mut trash_dir: Option<PathBuf> = None;
    if final_dir.exists() {
        let trash = canonical_root.join(format!(".trash-{name}-{}-{seq}", std::process::id()));
        fs::rename(&final_dir, &trash).map_err(|e| {
            let _ = fs::remove_dir_all(&staging_dir);
            EngineError::InvalidInput(format!("failed to move old snapshot `{name}` aside: {e}"))
        })?;
        trash_dir = Some(trash);
    }
    if let Err(e) = fs::rename(&staging_dir, &final_dir) {
        if let Some(ref trash) = trash_dir {
            let _ = fs::rename(trash, &final_dir);
        }
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(EngineError::InvalidInput(format!(
            "failed to commit snapshot `{name}`: {e}"
        )));
    }
    if let Some(trash) = trash_dir {
        let _ = fs::remove_dir_all(&trash);
    }

    let total_disk_bytes = dir_total_bytes(&final_dir);
    Ok(SavedSnapshotInfo {
        name: manifest.name,
        created_at_unix_secs: manifest.created_at_unix_secs,
        processed_tokens: manifest.processed_tokens,
        max_ctx: manifest.max_ctx,
        kv_mode: manifest.kv_mode,
        total_disk_bytes,
        state_bin_bytes: manifest.state_bin_bytes,
        spill_file_bytes: manifest.spill_file_bytes,
        token_ids_len: manifest.token_ids_len,
        compatible: true,
    })
}
