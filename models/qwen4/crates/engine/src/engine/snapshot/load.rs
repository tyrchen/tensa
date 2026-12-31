use std::{
    fs::{self, File},
    io::BufReader,
    path::Path,
};

use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement};

use super::{
    HashingReader, LoadedSnapshot, MANIFEST_FILENAME, ModelFingerprint, QsaLayerSnapshotMeta,
    SNAPSHOT_SCHEMA_VERSION, SPILL_FILENAME, STATE_BIN_FILENAME, STATE_BIN_MAGIC,
    SavedSnapshotInfo, SnapshotManifest, TOKENS_BIN_FILENAME, parse_gdn_dtype, preload_warm_tail,
    validate_snapshot_name,
};
use crate::engine::{
    cache::{LayerCache, ModelCache},
    config::TextConfig,
    error::{EngineError, Result},
    nvme_store::{DEFAULT_MAX_SPILL_BYTES, NvmeColdStore, default_spill_dir},
    paged_kv::{PAGE_TOKENS, PagedKvConfig, QsaKvMode, q4_page_bytes},
};

/// Loads a persisted KV snapshot `<snapshot_root>/<name>/` into a ready-to-run GPU [`ModelCache`].
///
/// For `PagedQ4Nvme` snapshots, `kv_pages.spill` is mounted **read-only** with a lazy session
/// overlay (`0` cold pages read into RAM up front except a small warm tail of recent pages),
/// keeping 1M snapshot loads under **~0.3 seconds** and RAM/VRAM under **~450 MiB**.
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] on invalid name, missing snapshot, fingerprint mismatch,
/// checksum corruption, or GPU/IO error.
#[allow(clippy::too_many_arguments)]
pub fn load_cache_snapshot<B: Backend>(
    ctx: &B,
    tc: &TextConfig,
    expected_fingerprint: &ModelFingerprint,
    snapshot_root: &Path,
    name: &str,
    overlay_spill_dir: Option<&Path>,
    hot_tokens_override: Option<u32>,
) -> Result<LoadedSnapshot<B>> {
    validate_snapshot_name(name)?;
    let canonical_root = fs::canonicalize(snapshot_root).map_err(|e| {
        EngineError::InvalidInput(format!(
            "snapshot root {} not accessible: {e}",
            snapshot_root.display()
        ))
    })?;
    let snap_dir = canonical_root.join(name);
    let canonical_snap = fs::canonicalize(&snap_dir)
        .map_err(|e| EngineError::InvalidInput(format!("snapshot `{name}` not found: {e}")))?;
    if !canonical_snap.starts_with(&canonical_root) || canonical_snap == canonical_root {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` resolves outside snapshot root"
        )));
    }

    let manifest_bytes = fs::read(canonical_snap.join(MANIFEST_FILENAME)).map_err(|e| {
        EngineError::InvalidInput(format!(
            "failed to read manifest for snapshot `{name}`: {e}"
        ))
    })?;
    let manifest: SnapshotManifest = serde_json::from_slice(&manifest_bytes).map_err(|e| {
        EngineError::InvalidInput(format!(
            "failed to parse manifest for snapshot `{name}`: {e}"
        ))
    })?;
    if manifest.schema_version != SNAPSHOT_SCHEMA_VERSION {
        return Err(EngineError::InvalidInput(format!(
            "unsupported snapshot `{name}` schema_version={} (expected {SNAPSHOT_SCHEMA_VERSION})",
            manifest.schema_version
        )));
    }
    if &manifest.fingerprint != expected_fingerprint {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` fingerprint mismatch: snapshot was created with a different model \
             checkpoint, architecture, or quantization profile"
        )));
    }
    if manifest.page_tokens != PAGE_TOKENS {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` page_tokens={} != engine PAGE_TOKENS={PAGE_TOKENS}",
            manifest.page_tokens
        )));
    }
    let gdn_dtype = parse_gdn_dtype(&manifest.gdn_state_dtype)?;
    let r = tc.indexer_compress_ratio.max(1);
    let hk = tc.num_key_value_heads as usize;
    let hd = tc.head_dim as usize;
    let idx_d = tc.indexer_head_dim as usize;
    let main_qsa_count = (0..tc.num_hidden_layers)
        .filter(|&i| tc.is_full_attention(i))
        .count();
    let expected_qsa_entries = main_qsa_count + usize::from(manifest.has_mtp_layer);
    if manifest.qsa_layers.len() != expected_qsa_entries {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` qsa_layers count {} != expected {expected_qsa_entries}",
            manifest.qsa_layers.len()
        )));
    }

    // Allocate the target GPU `ModelCache` (mounting read-only `kv_pages.spill` for PagedQ4Nvme).
    let is_paged_nvme = match manifest.kv_mode.as_str() {
        "PagedQ4Nvme" => true,
        "ContiguousBf16" => false,
        other => {
            return Err(EngineError::InvalidInput(format!(
                "unsupported snapshot `{name}` kv_mode `{other}`"
            )));
        }
    };

    let mut cache = if is_paged_nvme {
        let expected_pb = q4_page_bytes(tc.num_key_value_heads, tc.head_dim)
            .ok_or_else(|| EngineError::InvalidConfig("Q4 page_bytes overflow".to_owned()))?;
        if manifest.page_bytes != expected_pb {
            return Err(EngineError::InvalidInput(format!(
                "snapshot `{name}` page_bytes={} != expected {expected_pb}",
                manifest.page_bytes
            )));
        }
        let hot_pages = hot_tokens_override
            .map(|t| t.div_ceil(PAGE_TOKENS).max(1))
            .unwrap_or_else(|| manifest.hot_pages.max(1));
        let overlay_dir = overlay_spill_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(default_spill_dir);
        let pcfg = PagedKvConfig::new(
            manifest.max_ctx.max(PAGE_TOKENS),
            hot_pages,
            QsaKvMode::PagedQ4Nvme,
        )?
        .with_spill_dir(overlay_dir.clone());
        let spill_path = canonical_snap.join(SPILL_FILENAME);
        let spill_opt = if manifest.spill_total_slots > 0 {
            Some(spill_path.as_path())
        } else {
            None
        };
        let slot_slices: Vec<&[(u32, u64)]> = manifest
            .qsa_layers
            .iter()
            .map(|m| m.spill_slots.as_slice())
            .collect();
        let mut all_stores = NvmeColdStore::open_readonly_session(
            spill_opt,
            &overlay_dir,
            expected_pb,
            pcfg.num_logical_pages(),
            &slot_slices,
            DEFAULT_MAX_SPILL_BYTES,
        )?;
        let mtp_store = if manifest.has_mtp_layer {
            all_stores.pop()
        } else {
            None
        };
        let mut c = ModelCache::new_paged_with_stores(
            ctx,
            tc,
            &pcfg,
            manifest.eos_token_id,
            gdn_dtype,
            all_stores,
        )?;
        if manifest.has_mtp_layer {
            c.mtp_layer = Some(ModelCache::new_qsa_paged_layer_with_store(
                ctx, tc, &pcfg, mtp_store,
            )?);
        }
        c
    } else {
        let mut c = ModelCache::new_with_gdn_dtype(
            ctx,
            tc,
            manifest.max_ctx,
            manifest.eos_token_id,
            gdn_dtype,
        )?;
        if manifest.has_mtp_layer {
            c.mtp_layer = Some(c.new_mtp_layer(ctx, tc)?);
        }
        c
    };

    // Stream `state.bin` into GPU buffers while verifying exact BLAKE3 integrity!
    let state_file = File::open(canonical_snap.join(STATE_BIN_FILENAME)).map_err(|e| {
        EngineError::InvalidInput(format!("failed to open state.bin for `{name}`: {e}"))
    })?;
    let mut hr = HashingReader::new(BufReader::with_capacity(1024 * 1024, state_file));
    let mut magic = [0_u8; 8];
    hr.read_exact_hashed(&mut magic)?;
    if &magic != STATE_BIN_MAGIC {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` state.bin has invalid magic header"
        )));
    }
    let mut ver_buf = [0_u8; 4];
    hr.read_exact_hashed(&mut ver_buf)?;
    if u32::from_le_bytes(ver_buf) != SNAPSHOT_SCHEMA_VERSION {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` state.bin schema version mismatch"
        )));
    }

    let mut stage = Vec::new();
    let mut qsa_meta_iter = manifest.qsa_layers.iter();

    let read_qsa_layer = |hr: &mut HashingReader<BufReader<File>>,
                          layer: &mut LayerCache<B>,
                          meta: &QsaLayerSnapshotMeta,
                          stage: &mut Vec<u8>|
     -> Result<()> {
        if meta.offset > manifest.max_ctx {
            return Err(EngineError::InvalidInput(format!(
                "snapshot QSA layer offset {} > max_ctx {}",
                meta.offset, manifest.max_ctx
            )));
        }
        match layer {
            LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                max_ctx,
                offset,
            } => {
                let pend_len = pending_k.len_bytes();
                hr.read_section(ctx, pending_k, 0, pend_len, stage)?;
                let active_row_bytes = (meta.offset as usize) * hd * 2;
                let head_stride_bytes = (*max_ctx as usize) * hd * 2;
                for h in 0..hk {
                    let off = h * head_stride_bytes;
                    hr.read_section(ctx, k_cache, off, active_row_bytes, stage)?;
                    hr.read_section(ctx, v_cache, off, active_row_bytes, stage)?;
                }
                let cur_blocks = (meta.offset / r) as usize;
                hr.read_section(ctx, block_keys, 0, cur_blocks * idx_d * 2, stage)?;
                *offset = meta.offset;
                Ok(())
            }
            LayerCache::QsaPagedQ4 {
                pending_k,
                block_keys_i8,
                block_scales,
                offset,
                ..
            } => {
                let pend_len = pending_k.len_bytes();
                hr.read_section(ctx, pending_k, 0, pend_len, stage)?;
                let cur_blocks = (meta.offset / r) as usize;
                hr.read_section(ctx, block_keys_i8, 0, cur_blocks * idx_d, stage)?;
                hr.read_section(ctx, block_scales, 0, cur_blocks * 2, stage)?;
                *offset = meta.offset;
                Ok(())
            }
            LayerCache::DeltaNet { .. }
            | LayerCache::QsaPaged { .. }
            | LayerCache::QsaFrozenQ8 { .. } => Err(EngineError::InvalidInput(
                "unexpected layer cache variant during QSA snapshot load".to_owned(),
            )),
        }
    };

    for layer in &mut cache.layers {
        match layer {
            LayerCache::DeltaNet {
                conv_state,
                conv_active,
                recurrent_state,
                ple_conv_state,
                ple_ngram_tail,
                ple_active,
            } => {
                *conv_active = 0;
                *ple_active = 0;
                let cs_len = conv_state[0].len_bytes();
                hr.read_section(ctx, &mut conv_state[0], 0, cs_len, &mut stage)?;
                let rec_len = recurrent_state.len_bytes();
                hr.read_section(ctx, recurrent_state, 0, rec_len, &mut stage)?;
                if let Some(pcs) = ple_conv_state {
                    let p_len = pcs[0].len_bytes();
                    hr.read_section(ctx, &mut pcs[0], 0, p_len, &mut stage)?;
                }
                if let Some(pnt) = ple_ngram_tail {
                    let t_len = pnt[0].len_bytes();
                    hr.read_section(ctx, &mut pnt[0], 0, t_len, &mut stage)?;
                }
            }
            qsa => {
                let meta = qsa_meta_iter.next().ok_or_else(|| {
                    EngineError::InvalidInput("missing QSA layer metadata in manifest".to_owned())
                })?;
                read_qsa_layer(&mut hr, qsa, meta, &mut stage)?;
            }
        }
    }
    if let Some(mtp_l) = cache.mtp_layer.as_mut() {
        let meta = qsa_meta_iter.next().ok_or_else(|| {
            EngineError::InvalidInput("missing MTP QSA metadata in manifest".to_owned())
        })?;
        read_qsa_layer(&mut hr, mtp_l, meta, &mut stage)?;
    }
    if manifest.has_last_h {
        let hc_d_bytes = (tc.hc_count as usize)
            .checked_mul(tc.hidden_size as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| EngineError::InvalidConfig("last_h size overflow".to_owned()))?;
        let mut last_h = ctx.alloc_buffer(hc_d_bytes, Placement::Device)?;
        hr.read_section(ctx, &mut last_h, 0, hc_d_bytes, &mut stage)?;
        cache.last_h = Some(last_h);
    }

    let actual_state_hash = hr.hasher.finalize().to_hex().to_string();
    if hr.bytes_read != manifest.state_bin_bytes || actual_state_hash != manifest.state_bin_blake3 {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` state.bin integrity check failed (expected blake3={}, got {})",
            manifest.state_bin_blake3, actual_state_hash
        )));
    }

    // Warm-tail preload for `PagedQ4Nvme` so recent context is immediately hot in GPU memory!
    if is_paged_nvme {
        for layer in &mut cache.layers {
            preload_warm_tail(ctx, layer)?;
        }
        if let Some(mtp_l) = cache.mtp_layer.as_mut() {
            preload_warm_tail(ctx, mtp_l)?;
        }
    }

    // Ensure any async H2D uploads (CUDA) have completed before returning the ready cache.
    ctx.begin_concurrent_batch(true)?.commit_and_wait()?;

    // Restore optional `tokens.bin` with BLAKE3 verification.
    let mut token_ids = Vec::new();
    if manifest.token_ids_len > 0 {
        let tok_bytes = fs::read(canonical_snap.join(TOKENS_BIN_FILENAME)).map_err(|e| {
            EngineError::InvalidInput(format!("failed to read tokens.bin for `{name}`: {e}"))
        })?;
        let expected_tok_bytes = manifest
            .token_ids_len
            .checked_mul(4)
            .ok_or_else(|| EngineError::InvalidInput("tokens.bin length overflow".to_owned()))?;
        if tok_bytes.len() != expected_tok_bytes {
            return Err(EngineError::InvalidInput(format!(
                "snapshot `{name}` tokens.bin length {} != expected {expected_tok_bytes}",
                tok_bytes.len()
            )));
        }
        if let Some(ref expected_hash) = manifest.tokens_bin_blake3 {
            let actual = blake3::hash(&tok_bytes).to_hex().to_string();
            if &actual != expected_hash {
                return Err(EngineError::InvalidInput(format!(
                    "snapshot `{name}` tokens.bin checksum mismatch"
                )));
            }
        }
        token_ids.reserve(manifest.token_ids_len);
        for &chunk in tok_bytes.as_chunks::<4>().0 {
            token_ids.push(u32::from_le_bytes(chunk));
        }
    }

    cache.processed_tokens = manifest.processed_tokens;
    cache.rope_delta = manifest.rope_delta;
    cache.pending_pos_0 = manifest.pending_pos_0;
    let idx_r = tc.indexer_compress_ratio.max(1);
    cache.pending_pos_0_block = manifest.pending_pos_0_block.or_else(|| {
        (manifest.rope_delta != 0 && !manifest.processed_tokens.is_multiple_of(idx_r))
            .then_some(manifest.processed_tokens / idx_r)
    });
    cache.mtp_pending_pos_0 = manifest.mtp_pending_pos_0;
    cache.mtp_pending_pos_0_block = manifest.mtp_pending_pos_0_block;
    cache.gdn_state_dirty = false;

    Ok(LoadedSnapshot {
        cache,
        token_ids,
        manifest,
    })
}

/// Lists all valid persisted KV snapshots under `snapshot_root`, sorted newest-first.
///
/// # Errors
///
/// Returns [`EngineError::InvalidConfig`] if `snapshot_root` cannot be read.
pub fn list_cache_snapshots(
    snapshot_root: &Path,
    current_fingerprint: Option<&ModelFingerprint>,
) -> Result<Vec<SavedSnapshotInfo>> {
    if !snapshot_root.exists() {
        return Ok(Vec::new());
    }
    let rd = fs::read_dir(snapshot_root).map_err(|e| {
        EngineError::InvalidConfig(format!(
            "failed to list snapshot root {}: {e}",
            snapshot_root.display()
        ))
    })?;
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || validate_snapshot_name(&name).is_err() {
            continue;
        }
        let dir = entry.path();
        let manifest_path = dir.join(MANIFEST_FILENAME);
        let Ok(raw) = fs::read(&manifest_path) else {
            continue;
        };
        let Ok(m) = serde_json::from_slice::<SnapshotManifest>(&raw) else {
            continue;
        };
        let compatible = current_fingerprint.is_some_and(|fp| fp == &m.fingerprint);
        out.push(SavedSnapshotInfo {
            name: m.name,
            created_at_unix_secs: m.created_at_unix_secs,
            processed_tokens: m.processed_tokens,
            max_ctx: m.max_ctx,
            kv_mode: m.kv_mode,
            total_disk_bytes: dir_total_bytes(&dir),
            state_bin_bytes: m.state_bin_bytes,
            spill_file_bytes: m.spill_file_bytes,
            token_ids_len: m.token_ids_len,
            compatible,
        });
    }
    out.sort_by(|a, b| {
        b.created_at_unix_secs
            .cmp(&a.created_at_unix_secs)
            .then_with(|| a.name.cmp(&b.name))
    });
    Ok(out)
}

/// Deletes a persisted KV snapshot `<snapshot_root>/<name>/` safely after canonical-root
/// validation.
///
/// Returns `Ok(true)` if removed, `Ok(false)` if it did not exist.
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] on invalid name, traversal attempt, or IO error.
pub fn delete_cache_snapshot(snapshot_root: &Path, name: &str) -> Result<bool> {
    validate_snapshot_name(name)?;
    if !snapshot_root.exists() {
        return Ok(false);
    }
    let canonical_root = fs::canonicalize(snapshot_root).map_err(|e| {
        EngineError::InvalidConfig(format!(
            "failed to canonicalize snapshot root {}: {e}",
            snapshot_root.display()
        ))
    })?;
    let candidate = canonical_root.join(name);
    if !candidate.exists() {
        return Ok(false);
    }
    let canonical_target = fs::canonicalize(&candidate).map_err(|e| {
        EngineError::InvalidInput(format!("failed to resolve snapshot `{name}`: {e}"))
    })?;
    if !canonical_target.starts_with(&canonical_root) || canonical_target == canonical_root {
        return Err(EngineError::InvalidInput(format!(
            "snapshot `{name}` resolves outside snapshot root"
        )));
    }
    fs::remove_dir_all(&canonical_target).map_err(|e| {
        EngineError::InvalidInput(format!("failed to delete snapshot `{name}`: {e}"))
    })?;
    Ok(true)
}

pub(super) fn dir_total_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum()
        })
        .unwrap_or(0)
}
