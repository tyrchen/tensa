//! Persistent NVMe KV Snapshot Save / Load / List / Delete for Qwen4 `ModelCache`.
//!
//! Enables sub-second (`< 0.5s`) cold-restart recovery of up to **1,048,576-token (1M)** contexts
//! with zero re-prefill:
//! - **`manifest.json`**: versioned metadata, [`ModelFingerprint`] (architecture + checkpoint +
//!   quantization hash), QSA layer offsets & logical-page-to-slot tables, and `BLAKE3` checksums.
//! - **`state.bin`**: sequential binary dump of small resident state (30× DeltaNet conv + recurrent
//!   state + Layer-1 PLE state, 10+1× QSA `pending_k` + active `block_keys_i8` / `block_scales`,
//!   MTP `last_h`; or active `0..offset` BF16 KV for `<= 32K` `ContiguousBf16` caches).
//! - **`kv_pages.spill`** (`PagedQ4Nvme`): immutable `40 KiB` Group-32 Q4 page file exported via
//!   zero-copy CoW clone (`std::fs::copy` -> `fclonefileat` on macOS APFS / `copy_file_range` on
//!   Linux) or compact `base + overlay` merge, and mounted **read-only** on load with a lazy
//!   session-private CoW overlay so 6.4 GiB of 1M cold pages are never read into RAM up front.
//! - **`tokens.bin`** (optional): exact prefix `token_ids` (`u32` LE) so loaded snapshots can seed
//!   the server's automatic `PrefixCache` and skip exact prefix tokens on continuation.
#![forbid(unsafe_code)]
// Synchronous snapshot IO runs inside the dedicated engine actor / blocking calls; `std::fs` is
// intentionally isolated to this persistence module and `nvme_store.rs`.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::AtomicU64,
};

use serde::{Deserialize, Serialize};
use tensa_qwen4_backend::{Backend, DeviceBuffer, Placement};

use crate::engine::{
    cache::{GdnStateDtype, LayerCache, ModelCache},
    config::TextConfig,
    error::{EngineError, Result},
    paged_kv::PAGE_TOKENS,
};

/// Current on-disk snapshot format version.
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 1;

pub(super) const STATE_BIN_MAGIC: &[u8; 8] = b"TQ4KVSN1";
pub(super) const MANIFEST_FILENAME: &str = "manifest.json";
pub(super) const STATE_BIN_FILENAME: &str = "state.bin";
pub(super) const SPILL_FILENAME: &str = "kv_pages.spill";
pub(super) const TOKENS_BIN_FILENAME: &str = "tokens.bin";
pub(super) const WARM_TAIL_PRELOAD_PAGES: usize = 32; // Last 2,048 tokens preloaded hot on load (< 5 ms).

pub(super) static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Strict allowlist validator for persisted snapshot names (`^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$`).
///
/// Rejects path separators, `..`, leading dots, NUL bytes, whitespace, and names over 64 bytes.
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] if `name` violates the allowlist.
pub fn validate_snapshot_name(name: &str) -> Result<()> {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return Err(EngineError::InvalidInput(
            "snapshot name must be 1..=64 ASCII bytes matching ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"
                .to_owned(),
        ));
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return Err(EngineError::InvalidInput(format!(
            "snapshot name `{name}` must start with an ASCII letter or digit"
        )));
    }
    if !bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(EngineError::InvalidInput(format!(
            "snapshot name `{name}` contains invalid characters (allowed: a-z, A-Z, 0-9, _, -)"
        )));
    }
    Ok(())
}

/// Returns the default persistent snapshot root directory (`~/.cache/tensa/qwen4-kv-snapshots`,
/// overridable via `TENSA_QWEN4_KV_SNAPSHOT_DIR`).
#[must_use]
pub fn default_snapshot_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("TENSA_QWEN4_KV_SNAPSHOT_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".cache")
                .join("tensa")
                .join("qwen4-kv-snapshots");
        }
    }
    std::env::temp_dir().join("tensa-qwen4-kv-snapshots")
}

/// Deterministic compatibility fingerprint binding a persisted KV snapshot to the exact Qwen4
/// model checkpoint, architecture dimensions, and runtime quantization configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFingerprint {
    /// BLAKE3 hex digest of checkpoint `config.json`, sorted shard filenames/sizes, and runtime
    /// quantization profile (`dense_bits`, `ple_bits`, `vocab_filter`, `lm_head_bits`).
    pub checkpoint_blake3: String,
    /// Number of decoder layers (40 for Qwen4-35B-A3B).
    pub num_hidden_layers: usize,
    /// Model hidden size `D`.
    pub hidden_size: u32,
    /// Hyper-connection stream count (`4`).
    pub hc_count: u32,
    /// QSA query head count (`16`).
    pub num_attention_heads: u32,
    /// QSA KV head count (`2`).
    pub num_key_value_heads: u32,
    /// QSA head dimension (`256`).
    pub head_dim: u32,
    /// GDN key head count.
    pub linear_num_key_heads: u32,
    /// GDN value head count.
    pub linear_num_value_heads: u32,
    /// GDN key head dimension.
    pub linear_key_head_dim: u32,
    /// GDN conv kernel size.
    pub linear_conv_kernel_dim: u32,
    /// QSA sparse indexer head count (`4`).
    pub indexer_n_heads: u32,
    /// QSA sparse indexer head dimension (`128`).
    pub indexer_head_dim: u32,
    /// QSA sparse indexer compress ratio `r` (`4`).
    pub indexer_compress_ratio: u32,
    /// QSA sparse indexer token budget (`2048`).
    pub indexer_budget: u32,
    /// Full-attention QSA layer indices.
    pub full_attention_layers: Vec<usize>,
    /// PLE conv kernel size.
    pub ple_conv_kernel_size: u32,
    /// PLE n-gram size.
    pub ngram_size: usize,
}

impl ModelFingerprint {
    /// Builds a [`ModelFingerprint`] from `tc`, the model directory metadata, and a runtime
    /// quantization descriptor string (e.g. `dense=native|ple=native|lm=native|vocab=all`).
    #[must_use]
    pub fn compute(tc: &TextConfig, model_dir: &Path, runtime_quant_tag: &str) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"tensa-qwen4-kv-fp-v1\0");
        hasher.update(runtime_quant_tag.as_bytes());
        hasher.update(b"\0");
        if let Ok(cfg_bytes) = fs::read(model_dir.join("config.json")) {
            hasher.update(&cfg_bytes);
        }
        if let Ok(rd) = fs::read_dir(model_dir) {
            let mut shards: Vec<(String, u64)> = rd
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    if name.ends_with(".safetensors")
                        || name.ends_with(".safetensors.index.json")
                        || name.ends_with(".gguf")
                    {
                        let len = e.metadata().ok().map_or(0, |m| m.len());
                        Some((name, len))
                    } else {
                        None
                    }
                })
                .collect();
            shards.sort();
            for (name, len) in shards {
                hasher.update(name.as_bytes());
                hasher.update(&len.to_le_bytes());
            }
        }
        Self {
            checkpoint_blake3: hasher.finalize().to_hex().to_string(),
            num_hidden_layers: tc.num_hidden_layers,
            hidden_size: tc.hidden_size,
            hc_count: tc.hc_count,
            num_attention_heads: tc.num_attention_heads,
            num_key_value_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            linear_num_key_heads: tc.linear_num_key_heads,
            linear_num_value_heads: tc.linear_num_value_heads,
            linear_key_head_dim: tc.linear_key_head_dim,
            linear_conv_kernel_dim: tc.linear_conv_kernel_dim,
            indexer_n_heads: tc.indexer_n_heads,
            indexer_head_dim: tc.indexer_head_dim,
            indexer_compress_ratio: tc.indexer_compress_ratio,
            indexer_budget: tc.indexer_budget,
            full_attention_layers: (0..tc.num_hidden_layers)
                .filter(|&i| tc.is_full_attention(i))
                .collect(),
            ple_conv_kernel_size: tc.ple_conv_kernel_size,
            ngram_size: tc.ngram_size,
        }
    }
}

/// Per-QSA-layer metadata persisted inside [`SnapshotManifest`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QsaLayerSnapshotMeta {
    /// Decoder layer index (`None` for the embedded 1-layer Lightning MTP QSA cache).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer_index: Option<usize>,
    /// Number of tokens written in this QSA layer.
    pub offset: u32,
    /// Number of completed indexer blocks (`offset / r`) stored in `state.bin`.
    pub cur_blocks: u32,
    /// Sparse `(logical_page, file_slot)` table into `kv_pages.spill` (empty for
    /// `ContiguousBf16`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spill_slots: Vec<(u32, u64)>,
}

/// Persisted on-disk snapshot manifest (`manifest.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotManifest {
    /// Format schema version ([`SNAPSHOT_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Validated snapshot name.
    pub name: String,
    /// Creation timestamp (UNIX epoch seconds).
    pub created_at_unix_secs: u64,
    /// Model checkpoint + architecture + quantization fingerprint.
    pub fingerprint: ModelFingerprint,
    /// Number of prefilled/decoded tokens represented by this snapshot.
    pub processed_tokens: u32,
    /// Interleaved MRoPE position delta persisted for multimodal continuations (`0` for text-only
    /// snapshots; defaults to `0` when loading legacy snapshots, `clade:DES-508`).
    #[serde(default)]
    pub rope_delta: i32,
    /// 3D `(T, H, W)` coordinates of the trailing partial QSA indexer block (`clade:DES-508`).
    #[serde(default)]
    pub pending_pos_0: [i32; 3],
    /// Block index owning `pending_pos_0` for straddling prefill->decode indexer blocks.
    #[serde(default)]
    pub pending_pos_0_block: Option<u32>,
    /// 3D `(T, H, W)` coordinates of the trailing partial `mtp_layer` QSA indexer block
    /// (`clade:DES-508`).
    #[serde(default)]
    pub mtp_pending_pos_0: [i32; 3],
    /// Block index owning `mtp_pending_pos_0` for straddling prefill->decode MTP indexer blocks.
    #[serde(default)]
    pub mtp_pending_pos_0_block: Option<u32>,
    /// Cache context capacity (`max_ctx`) at save time.
    pub max_ctx: u32,
    /// EOS token ID used for Layer-1 PLE n-gram tail padding.
    pub eos_token_id: i32,
    /// DeltaNet recurrent state dtype (`Fp32`, `Fp16`, or `Int8PerRow`).
    pub gdn_state_dtype: String,
    /// Persisted KV mode (`ContiguousBf16` or `PagedQ4Nvme`).
    pub kv_mode: String,
    /// Logical page size in tokens (`64`).
    pub page_tokens: u32,
    /// Byte size per Q4 cold page (`40,960` for `PagedQ4Nvme`, `0` for `ContiguousBf16`).
    pub page_bytes: usize,
    /// Hot-pool page count hint from save time.
    pub hot_pages: u32,
    /// Byte length of `state.bin`.
    pub state_bin_bytes: u64,
    /// Hex `BLAKE3` checksum of `state.bin`.
    pub state_bin_blake3: String,
    /// Byte length of `kv_pages.spill` (`0` when no cold pages exist).
    pub spill_file_bytes: u64,
    /// Total 40 KiB page slots inside `kv_pages.spill`.
    pub spill_total_slots: u64,
    /// Number of prefix token IDs stored in `tokens.bin` (`0` if omitted).
    pub token_ids_len: usize,
    /// Hex `BLAKE3` checksum of `tokens.bin` (when `token_ids_len > 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_bin_blake3: Option<String>,
    /// Whether the 1-layer Lightning MTP QSA cache was persisted.
    pub has_mtp_layer: bool,
    /// Whether `last_h` (MTP last hidden state) was persisted.
    pub has_last_h: bool,
    /// Per-QSA-layer offsets and cold spill slot tables (main layers + optional MTP layer at end).
    pub qsa_layers: Vec<QsaLayerSnapshotMeta>,
}

/// Summary of one persisted snapshot returned by [`list_cache_snapshots`] and
/// `save_cache_snapshot`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedSnapshotInfo {
    /// Snapshot name.
    pub name: String,
    /// Creation timestamp (UNIX epoch seconds).
    pub created_at_unix_secs: u64,
    /// Number of tokens captured in this snapshot.
    pub processed_tokens: u32,
    /// Context capacity (`max_ctx`).
    pub max_ctx: u32,
    /// KV mode (`ContiguousBf16` or `PagedQ4Nvme`).
    pub kv_mode: String,
    /// Total on-disk bytes (`manifest.json` + `state.bin` + `kv_pages.spill` + `tokens.bin`).
    pub total_disk_bytes: u64,
    /// Resident state blob size (`state.bin`).
    pub state_bin_bytes: u64,
    /// Read-only cold page file size (`kv_pages.spill`).
    pub spill_file_bytes: u64,
    /// Number of saved prefix tokens (`tokens.bin`).
    pub token_ids_len: usize,
    /// Whether this snapshot's [`ModelFingerprint`] matches the currently loaded model.
    pub compatible: bool,
}

/// Result of [`load_cache_snapshot`]: a ready-to-run GPU [`ModelCache`] + restored prefix tokens.
#[derive(Debug)]
pub struct LoadedSnapshot<B: Backend> {
    /// Restored GPU cache (with read-only CoW `kv_pages.spill` base mounted for `PagedQ4Nvme`).
    pub cache: ModelCache<B>,
    /// Restored prefix token IDs (empty if the snapshot was saved without token IDs).
    pub token_ids: Vec<u32>,
    /// Parsed & verified snapshot manifest.
    pub manifest: SnapshotManifest,
}

pub(super) fn gdn_dtype_to_str(d: GdnStateDtype) -> &'static str {
    match d {
        GdnStateDtype::Fp32 => "Fp32",
        GdnStateDtype::Fp16 => "Fp16",
        GdnStateDtype::Int8PerRow => "Int8PerRow",
    }
}

pub(super) fn parse_gdn_dtype(s: &str) -> Result<GdnStateDtype> {
    match s {
        "Fp32" => Ok(GdnStateDtype::Fp32),
        "Fp16" => Ok(GdnStateDtype::Fp16),
        "Int8PerRow" => Ok(GdnStateDtype::Int8PerRow),
        other => Err(EngineError::InvalidInput(format!(
            "unsupported snapshot gdn_state_dtype `{other}`"
        ))),
    }
}

pub(super) fn ensure_canonical_root(snapshot_root: &Path) -> Result<PathBuf> {
    let raw = snapshot_root.to_string_lossy();
    if raw.is_empty() || raw.contains('\0') {
        return Err(EngineError::InvalidConfig(
            "snapshot root directory must be non-empty and contain no NUL bytes".to_owned(),
        ));
    }
    #[cfg(unix)]
    {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(snapshot_root)
            .map_err(|e| {
                EngineError::InvalidConfig(format!(
                    "failed to create snapshot root {}: {e}",
                    snapshot_root.display()
                ))
            })?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(snapshot_root).map_err(|e| {
            EngineError::InvalidConfig(format!(
                "failed to create snapshot root {}: {e}",
                snapshot_root.display()
            ))
        })?;
    }
    fs::canonicalize(snapshot_root).map_err(|e| {
        EngineError::InvalidConfig(format!(
            "failed to canonicalize snapshot root {}: {e}",
            snapshot_root.display()
        ))
    })
}

pub(super) fn open_private_write(path: &Path) -> Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        opts.mode(0o600);
    }
    opts.open(path)
        .map_err(|e| EngineError::InvalidInput(format!("failed to create {}: {e}", path.display())))
}

pub(super) struct HashingWriter<W: Write> {
    inner: W,
    hasher: blake3::Hasher,
    bytes_written: u64,
}

impl<W: Write> HashingWriter<W> {
    pub(super) fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: blake3::Hasher::new(),
            bytes_written: 0,
        }
    }

    fn write_all_hashed(&mut self, data: &[u8]) -> Result<()> {
        self.hasher.update(data);
        self.inner
            .write_all(data)
            .map_err(|e| EngineError::InvalidInput(format!("snapshot write failed: {e}")))?;
        self.bytes_written = self.bytes_written.saturating_add(data.len() as u64);
        Ok(())
    }

    fn write_section<B: Backend>(
        &mut self,
        ctx: &B,
        buf: &B::Buffer,
        byte_offset: usize,
        byte_len: usize,
        stage: &mut Vec<u8>,
    ) -> Result<()> {
        let len_u64 = byte_len as u64;
        self.write_all_hashed(&len_u64.to_le_bytes())?;
        if byte_len == 0 {
            return Ok(());
        }
        const CHUNK: usize = 4 * 1024 * 1024;
        let mut remaining = byte_len;
        let mut off = byte_offset;
        while remaining > 0 {
            let n = remaining.min(CHUNK);
            if stage.len() < n {
                stage.resize(n, 0);
            }
            let slice = stage
                .get_mut(..n)
                .ok_or_else(|| EngineError::InvalidInput("staging slice error".to_owned()))?;
            ctx.read_device_bytes_at(buf, off, slice)?;
            self.write_all_hashed(slice)?;
            off = off
                .checked_add(n)
                .ok_or_else(|| EngineError::InvalidInput("snapshot offset overflow".to_owned()))?;
            remaining -= n;
        }
        Ok(())
    }
}

pub(super) struct HashingReader<R: Read> {
    inner: R,
    hasher: blake3::Hasher,
    bytes_read: u64,
}

impl<R: Read> HashingReader<R> {
    pub(super) fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: blake3::Hasher::new(),
            bytes_read: 0,
        }
    }

    fn read_exact_hashed(&mut self, dst: &mut [u8]) -> Result<()> {
        self.inner
            .read_exact(dst)
            .map_err(|e| EngineError::InvalidInput(format!("snapshot read failed: {e}")))?;
        self.hasher.update(dst);
        self.bytes_read = self.bytes_read.saturating_add(dst.len() as u64);
        Ok(())
    }

    fn read_section<B: Backend>(
        &mut self,
        ctx: &B,
        buf: &mut B::Buffer,
        byte_offset: usize,
        expected_len: usize,
        stage: &mut Vec<u8>,
    ) -> Result<()> {
        let mut len_buf = [0_u8; 8];
        self.read_exact_hashed(&mut len_buf)?;
        let stored_len = u64::from_le_bytes(len_buf) as usize;
        if stored_len != expected_len {
            return Err(EngineError::InvalidInput(format!(
                "snapshot state.bin section size mismatch: stored {stored_len} B, expected \
                 {expected_len} B"
            )));
        }
        if expected_len == 0 {
            return Ok(());
        }
        const CHUNK: usize = 4 * 1024 * 1024;
        let mut remaining = expected_len;
        let mut off = byte_offset;
        while remaining > 0 {
            let n = remaining.min(CHUNK);
            if stage.len() < n {
                stage.resize(n, 0);
            }
            let slice = stage
                .get_mut(..n)
                .ok_or_else(|| EngineError::InvalidInput("staging slice error".to_owned()))?;
            self.read_exact_hashed(slice)?;
            ctx.write_device_bytes_at(buf, off, slice)?;
            off = off
                .checked_add(n)
                .ok_or_else(|| EngineError::InvalidInput("snapshot offset overflow".to_owned()))?;
            remaining -= n;
        }
        Ok(())
    }
}

/// Flushes every resident hot page that is dirty or not yet persisted into `cold_store` so the
/// exported `kv_pages.spill` contains 100% of active logical pages for this QSA layer.
pub(super) fn flush_all_resident_to_cold<B: Backend>(
    ctx: &B,
    layer: &mut LayerCache<B>,
) -> Result<()> {
    let LayerCache::QsaPagedQ4 {
        kv_pool,
        page_bytes,
        page_table,
        cold_store: Some(cold_store),
        ..
    } = layer
    else {
        return Ok(());
    };
    let resident = page_table.resident_pages();
    let to_flush: Vec<(u32, u32)> = resident
        .into_iter()
        .filter(|&(lp, _, dirty)| dirty || !cold_store.contains(lp))
        .map(|(lp, pp, _)| (lp, pp))
        .collect();
    if to_flush.is_empty() {
        return Ok(());
    }
    let pb = *page_bytes;
    if kv_pool.placement() == Placement::Host {
        let bytes = kv_pool.as_bytes()?;
        let mut batch_pages: Vec<(u32, &[u8])> = Vec::with_capacity(to_flush.len());
        for &(lp, pp) in &to_flush {
            let off = (pp as usize).checked_mul(pb).ok_or_else(|| {
                EngineError::InvalidInput("kv_pool page byte offset overflow".to_owned())
            })?;
            let end = off.checked_add(pb).ok_or_else(|| {
                EngineError::InvalidInput("kv_pool page byte end overflow".to_owned())
            })?;
            let slice = bytes.get(off..end).ok_or_else(|| {
                EngineError::InvalidInput("kv_pool page slice out of bounds".to_owned())
            })?;
            batch_pages.push((lp, slice));
        }
        cold_store.write_pages_batch(&batch_pages)?;
    } else {
        let mut stage = vec![0_u8; pb];
        for &(lp, pp) in &to_flush {
            let off = (pp as usize).checked_mul(pb).ok_or_else(|| {
                EngineError::InvalidInput("kv_pool page byte offset overflow".to_owned())
            })?;
            ctx.read_device_bytes_at(kv_pool, off, &mut stage)?;
            cold_store.write_page(lp, &stage)?;
        }
    }
    for &(_, pp) in &to_flush {
        page_table.mark_clean(pp);
    }
    Ok(())
}

/// Preloads up to `WARM_TAIL_PRELOAD_PAGES` (most recent 2,048 tokens) from `cold_store` into
/// `kv_pool` right after loading a persisted `PagedQ4Nvme` snapshot so first-token decode hits
/// hot GPU memory immediately.
pub(super) fn preload_warm_tail<B: Backend>(ctx: &B, layer: &mut LayerCache<B>) -> Result<()> {
    let LayerCache::QsaPagedQ4 {
        kv_pool,
        page_bytes,
        page_table_buf,
        page_table,
        cold_store: Some(cold_store),
        offset,
        ..
    } = layer
    else {
        return Ok(());
    };
    if *offset == 0 {
        return Ok(());
    }
    let total_pages = offset.div_ceil(PAGE_TOKENS);
    let hot_cap = page_table.hot_pages() as usize;
    let preload_n = (total_pages as usize)
        .min(hot_cap)
        .min(WARM_TAIL_PRELOAD_PAGES);
    let start_lp = total_pages.saturating_sub(preload_n as u32);
    let mut plan: Vec<(u32, u32)> = Vec::with_capacity(preload_n);
    for lp in start_lp..total_pages {
        if cold_store.contains(lp) {
            let pp = page_table.preload_clean_page(lp)?;
            plan.push((lp, pp));
        }
    }
    let pb = *page_bytes;
    if !plan.is_empty() {
        if kv_pool.placement() == Placement::Host {
            let bytes = kv_pool.as_mut_bytes()?;
            let mut pp_to_lp: Vec<Option<u32>> = vec![None; bytes.len() / pb];
            for &(lp, pp) in &plan {
                if let Some(slot) = pp_to_lp.get_mut(pp as usize) {
                    *slot = Some(lp);
                }
            }
            let mut jobs: Vec<(u32, &mut [u8])> = Vec::with_capacity(plan.len());
            for (pp, slice) in bytes.chunks_exact_mut(pb).enumerate() {
                if let Some(lp) = pp_to_lp.get(pp).copied().flatten() {
                    jobs.push((lp, slice));
                }
            }
            cold_store.read_pages_batch(&mut jobs)?;
        } else {
            let mut stage = vec![0_u8; pb];
            for &(lp, pp) in &plan {
                let off = (pp as usize).checked_mul(pb).ok_or_else(|| {
                    EngineError::InvalidInput("kv_pool preload offset overflow".to_owned())
                })?;
                cold_store.read_page(lp, &mut stage)?;
                ctx.write_device_bytes_at(kv_pool, off, &stage)?;
            }
        }
    }
    // Always mark spilled whenever any written page remains cold (not in `kv_pool`).
    if (plan.len() as u32) < total_pages {
        page_table.mark_spilled();
    }
    page_table_buf.write_slice(page_table.logical_to_phys_slice())?;
    Ok(())
}

mod io;
mod load;

pub use io::save_cache_snapshot;
pub use load::{delete_cache_snapshot, list_cache_snapshots, load_cache_snapshot};

#[cfg(test)]
mod tests {
    use super::validate_snapshot_name;

    #[test]
    fn test_should_enforce_strict_snapshot_name_allowlist() {
        assert!(validate_snapshot_name("repo-tensa_v1").is_ok());
        assert!(validate_snapshot_name("A").is_ok());
        assert!(validate_snapshot_name("0123456789abcdef").is_ok());
        assert!(validate_snapshot_name(&"a".repeat(64)).is_ok());

        assert!(validate_snapshot_name("").is_err());
        assert!(validate_snapshot_name(&"a".repeat(65)).is_err());
        assert!(validate_snapshot_name(".hidden").is_err());
        assert!(validate_snapshot_name("-dash").is_err());
        assert!(validate_snapshot_name("_under").is_err());
        assert!(validate_snapshot_name("../escape").is_err());
        assert!(validate_snapshot_name("a/b").is_err());
        assert!(validate_snapshot_name("a\\b").is_err());
        assert!(validate_snapshot_name("a b").is_err());
        assert!(validate_snapshot_name("a\0b").is_err());
    }
}
