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
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement};

use crate::engine::{
    cache::{GdnStateDtype, LayerCache, ModelCache},
    config::TextConfig,
    error::{EngineError, Result},
    nvme_store::{DEFAULT_MAX_SPILL_BYTES, NvmeColdStore, default_spill_dir},
    paged_kv::{PAGE_TOKENS, PagedKvConfig, QsaKvMode, q4_page_bytes},
};

/// Current on-disk snapshot format version.
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 1;

const STATE_BIN_MAGIC: &[u8; 8] = b"TQ4KVSN1";
const MANIFEST_FILENAME: &str = "manifest.json";
const STATE_BIN_FILENAME: &str = "state.bin";
const SPILL_FILENAME: &str = "kv_pages.spill";
const TOKENS_BIN_FILENAME: &str = "tokens.bin";
const WARM_TAIL_PRELOAD_PAGES: usize = 32; // Last 2,048 tokens preloaded hot on load (< 5 ms).

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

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

fn gdn_dtype_to_str(d: GdnStateDtype) -> &'static str {
    match d {
        GdnStateDtype::Fp32 => "Fp32",
        GdnStateDtype::Fp16 => "Fp16",
        GdnStateDtype::Int8PerRow => "Int8PerRow",
    }
}

fn parse_gdn_dtype(s: &str) -> Result<GdnStateDtype> {
    match s {
        "Fp32" => Ok(GdnStateDtype::Fp32),
        "Fp16" => Ok(GdnStateDtype::Fp16),
        "Int8PerRow" => Ok(GdnStateDtype::Int8PerRow),
        other => Err(EngineError::InvalidInput(format!(
            "unsupported snapshot gdn_state_dtype `{other}`"
        ))),
    }
}

fn ensure_canonical_root(snapshot_root: &Path) -> Result<PathBuf> {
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

fn open_private_write(path: &Path) -> Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        opts.mode(0o600);
    }
    opts.open(path)
        .map_err(|e| EngineError::InvalidInput(format!("failed to create {}: {e}", path.display())))
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: blake3::Hasher,
    bytes_written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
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

struct HashingReader<R: Read> {
    inner: R,
    hasher: blake3::Hasher,
    bytes_read: u64,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R) -> Self {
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
fn flush_all_resident_to_cold<B: Backend>(ctx: &B, layer: &mut LayerCache<B>) -> Result<()> {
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
fn preload_warm_tail<B: Backend>(ctx: &B, layer: &mut LayerCache<B>) -> Result<()> {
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

fn dir_total_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum()
        })
        .unwrap_or(0)
}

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
