//! Content-addressed, 16 KiB page-aligned immutable weight arena cache for zero-copy
//! cross-process sharing (`clade:RFC-169`, `clade:DES-577` Scheme B).
//!
//! Multiple independent processes (e.g., `tensa serve` + `tensa train` / `tensa eval` / tests)
//! map the exact same read-only `.arena` file via `mmap(PROT_READ, MAP_SHARED)` and wrap it with
//! `MTLDevice::newBufferWithBytesNoCopy` on Apple Silicon so all processes share one physical copy
//! in unified DRAM and OS page cache.
#![forbid(unsafe_code)]

use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::error::{BackendError, Result};

/// Page alignment for shared read-only weight arenas (`16 KiB` = Apple Silicon VM page size,
/// also an exact multiple of 4 KiB pages on Linux/x86_64).
pub const SHARED_ARENA_PAGE_BYTES: usize = 16 * 1024;

/// Environment variable overriding the shared arena cache directory.
pub const SHARED_ARENA_DIR_ENV: &str = "TENSA_SHARED_ARENA_DIR";

/// Current metadata schema version for `.meta.json` sidecar files.
const SCHEMA_VERSION: u32 = 1;

/// Maximum validated key length in bytes.
const MAX_KEY_BYTES: usize = 128;

/// Metadata sidecar written atomically alongside each `<key>.arena` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SharedArenaMeta {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Validated content-addressed cache key.
    pub key: String,
    /// Logical byte length of the packed weight tensors.
    pub logical_bytes: usize,
    /// Physical file length on disk (padded to a non-zero multiple of `16 KiB`).
    pub aligned_bytes: usize,
    /// Hex-encoded BLAKE3 digest of the logical bytes (`0..logical_bytes`).
    pub blake3_hex: String,
    /// Unix epoch seconds when the arena file was materialized.
    pub created_at_unix_s: u64,
}

/// Validates a content-addressed cache key against a strict ASCII allowlist
/// (`^[a-zA-Z0-9._-]{1,128}$`, rejecting path separators, `..`, and leading dots).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `key` violates the allowlist.
pub fn validate_arena_key(key: &str) -> Result<()> {
    if key.is_empty() || key.len() > MAX_KEY_BYTES {
        return Err(BackendError::InvalidArgs {
            kernel: "SharedArenaCache::validate_arena_key",
            reason: format!(
                "shared arena key length {} must be in 1..={MAX_KEY_BYTES}",
                key.len()
            ),
        });
    }
    if key.starts_with('.') || key.contains("..") {
        return Err(BackendError::InvalidArgs {
            kernel: "SharedArenaCache::validate_arena_key",
            reason: format!("shared arena key '{key}' must not start with '.' or contain '..'"),
        });
    }
    if !key
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(BackendError::InvalidArgs {
            kernel: "SharedArenaCache::validate_arena_key",
            reason: format!("shared arena key '{key}' contains characters outside [a-zA-Z0-9._-]"),
        });
    }
    Ok(())
}

/// Rounds `len` up to the next non-zero multiple of [`SHARED_ARENA_PAGE_BYTES`].
///
/// # Errors
///
/// Returns [`BackendError::Allocation`] on `usize` overflow.
pub fn align_arena_file_len(len: usize) -> Result<usize> {
    let min_len = if len == 0 { 1 } else { len };
    let rem = min_len % SHARED_ARENA_PAGE_BYTES;
    if rem == 0 {
        Ok(min_len)
    } else {
        match min_len.checked_add(SHARED_ARENA_PAGE_BYTES - rem) {
            Some(aligned) => Ok(aligned),
            None => Err(BackendError::Allocation(
                "shared arena page alignment overflow".to_owned(),
            )),
        }
    }
}

/// Streaming writer that writes bytes into a buffered file while simultaneously updating a
/// BLAKE3 digest and tracking the exact byte count written.
#[allow(clippy::disallowed_types)]
pub struct HashingArenaWriter<'a> {
    inner: BufWriter<&'a mut File>,
    hasher: blake3::Hasher,
    written: usize,
}

impl fmt::Debug for HashingArenaWriter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HashingArenaWriter")
            .field("written", &self.written)
            .finish_non_exhaustive()
    }
}

impl<'a> HashingArenaWriter<'a> {
    #[allow(clippy::disallowed_types)]
    fn new(file: &'a mut File) -> Self {
        Self {
            inner: BufWriter::with_capacity(1024 * 1024, file),
            hasher: blake3::Hasher::new(),
            written: 0,
        }
    }

    /// Writes `bytes` into the arena stream and updates the content hash.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Io`] on write failure or [`BackendError::Allocation`] on overflow.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.inner.write_all(bytes)?;
        self.hasher.update(bytes);
        self.written = self.written.checked_add(bytes.len()).ok_or_else(|| {
            BackendError::Allocation("arena writer byte count overflow".to_owned())
        })?;
        Ok(())
    }

    /// Writes `count` zero bytes (used for 256-byte intra-arena alignment padding).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Io`] on write failure.
    pub fn write_zeros(&mut self, mut count: usize) -> Result<()> {
        const ZERO_BUF: [u8; 4096] = [0_u8; 4096];
        while count > 0 {
            let chunk = count.min(ZERO_BUF.len());
            self.write_bytes(&ZERO_BUF[..chunk])?;
            count -= chunk;
        }
        Ok(())
    }

    /// Total logical bytes written so far.
    #[must_use]
    pub const fn written(&self) -> usize {
        self.written
    }

    fn finish_and_pad(mut self, aligned_bytes: usize) -> Result<String> {
        let pad_len = aligned_bytes.saturating_sub(self.written);
        if pad_len > 0 {
            const ZERO_BUF: [u8; 4096] = [0_u8; 4096];
            let mut rem = pad_len;
            while rem > 0 {
                let chunk = rem.min(ZERO_BUF.len());
                self.inner.write_all(&ZERO_BUF[..chunk])?;
                rem -= chunk;
            }
        }
        self.inner.flush()?;
        Ok(self.hasher.finalize().to_hex().to_string())
    }
}

use std::fmt;

/// Immutable content-addressed cache of 16 KiB page-aligned weight arena files.
#[derive(Debug, Clone)]
pub struct SharedArenaCache {
    dir: PathBuf,
}

impl Default for SharedArenaCache {
    fn default() -> Self {
        Self::new(Self::default_dir())
    }
}

impl SharedArenaCache {
    /// Resolves the default shared arena cache directory (`$TENSA_SHARED_ARENA_DIR` or
    /// `$HOME/.cache/tensa/arenas`).
    #[must_use]
    pub fn default_dir() -> PathBuf {
        if let Ok(override_dir) = std::env::var(SHARED_ARENA_DIR_ENV) {
            let trimmed = override_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
        PathBuf::from(home)
            .join(".cache")
            .join("tensa")
            .join("arenas")
    }

    /// Creates a cache rooted at `dir`.
    #[must_use]
    pub const fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// Returns the root cache directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Returns the path to `<key>.arena` after validating `key`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `key` fails allowlist validation.
    pub fn arena_path(&self, key: &str) -> Result<PathBuf> {
        validate_arena_key(key)?;
        Ok(self.dir.join(format!("{key}.arena")))
    }

    /// Returns the path to `<key>.meta.json` after validating `key`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `key` fails allowlist validation.
    pub fn meta_path(&self, key: &str) -> Result<PathBuf> {
        validate_arena_key(key)?;
        Ok(self.dir.join(format!("{key}.meta.json")))
    }

    /// Checks whether a valid, complete, page-aligned `<key>.arena` already exists on disk.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `key` is invalid.
    #[allow(clippy::disallowed_methods)]
    pub fn lookup(
        &self,
        key: &str,
        expected_logical_bytes: usize,
    ) -> Result<Option<(PathBuf, SharedArenaMeta)>> {
        let arena_path = self.arena_path(key)?;
        let meta_path = self.meta_path(key)?;
        Ok(Self::try_load_valid(
            &arena_path,
            &meta_path,
            key,
            expected_logical_bytes,
        ))
    }

    /// Returns an existing valid `<key>.arena` or materializes it atomically under a per-key
    /// exclusive `flock` so concurrent processes never race or observe partial files.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid key, I/O error, or byte-length mismatch from `writer`.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn get_or_materialize<F>(
        &self,
        key: &str,
        logical_bytes: usize,
        writer: F,
    ) -> Result<(PathBuf, SharedArenaMeta)>
    where
        F: FnOnce(&mut HashingArenaWriter<'_>) -> Result<()>,
    {
        let arena_path = self.arena_path(key)?;
        let meta_path = self.meta_path(key)?;

        // Fast lock-free cache hit check.
        if let Some(hit) = Self::try_load_valid(&arena_path, &meta_path, key, logical_bytes) {
            return Ok(hit);
        }

        std::fs::create_dir_all(&self.dir)?;
        let lock_path = self.dir.join(format!("{key}.build.lock"));
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        lock_file.lock()?;

        // Double-check after acquiring the single-writer build lock.
        if let Some(hit) = Self::try_load_valid(&arena_path, &meta_path, key, logical_bytes) {
            return Ok(hit);
        }

        let aligned_bytes = align_arena_file_len(logical_bytes)?;
        let pid = std::process::id();
        let tmp_arena = self.dir.join(format!(".{key}.{pid}.arena.tmp"));
        let tmp_meta = self.dir.join(format!(".{key}.{pid}.meta.tmp"));

        let write_result = (|| -> Result<SharedArenaMeta> {
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_arena)?;
            let mut hashing_writer = HashingArenaWriter::new(&mut file);
            writer(&mut hashing_writer)?;
            if hashing_writer.written() != logical_bytes {
                return Err(BackendError::InvalidArgs {
                    kernel: "SharedArenaCache::get_or_materialize",
                    reason: format!(
                        "writer emitted {} bytes, expected {logical_bytes} for '{key}'",
                        hashing_writer.written()
                    ),
                });
            }
            let blake3_hex = hashing_writer.finish_and_pad(aligned_bytes)?;
            file.sync_all()?;
            drop(file);

            let meta = SharedArenaMeta {
                schema_version: SCHEMA_VERSION,
                key: key.to_owned(),
                logical_bytes,
                aligned_bytes,
                blake3_hex,
                created_at_unix_s: unix_now_s(),
            };
            let meta_bytes =
                serde_json::to_vec_pretty(&meta).map_err(|e| BackendError::InvalidArgs {
                    kernel: "SharedArenaCache::get_or_materialize",
                    reason: format!("failed to serialize arena meta: {e}"),
                })?;
            std::fs::write(&tmp_meta, meta_bytes)?;
            std::fs::rename(&tmp_arena, &arena_path)?;
            std::fs::rename(&tmp_meta, &meta_path)?;
            Ok(meta)
        })();

        match write_result {
            Ok(meta) => {
                tracing::info!(
                    key,
                    logical_bytes,
                    aligned_bytes,
                    path = %arena_path.display(),
                    "materialized 16 KiB-aligned shared weight arena cache"
                );
                Ok((arena_path, meta))
            }
            Err(err) => {
                let _ = std::fs::remove_file(&tmp_arena);
                let _ = std::fs::remove_file(&tmp_meta);
                Err(err)
            }
        }
    }

    #[allow(clippy::disallowed_methods)]
    fn try_load_valid(
        arena_path: &Path,
        meta_path: &Path,
        expected_key: &str,
        expected_logical_bytes: usize,
    ) -> Option<(PathBuf, SharedArenaMeta)> {
        let meta_bytes = std::fs::read(meta_path).ok()?;
        let meta: SharedArenaMeta = serde_json::from_slice(&meta_bytes).ok()?;
        if meta.schema_version != SCHEMA_VERSION
            || meta.key != expected_key
            || meta.logical_bytes != expected_logical_bytes
            || meta.aligned_bytes == 0
            || !meta.aligned_bytes.is_multiple_of(SHARED_ARENA_PAGE_BYTES)
            || meta.aligned_bytes < meta.logical_bytes
        {
            return None;
        }
        let file_meta = std::fs::metadata(arena_path).ok()?;
        if file_meta.len() != meta.aligned_bytes as u64 {
            return None;
        }
        Some((arena_path.to_path_buf(), meta))
    }
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_arena_key_rejects_traversal_and_bad_chars() {
        assert!(validate_arena_key("qwen4_35b-q4.v1").is_ok());
        assert!(validate_arena_key("").is_err());
        assert!(validate_arena_key("../escape").is_err());
        assert!(validate_arena_key(".hidden").is_err());
        assert!(validate_arena_key("a/b").is_err());
        assert!(validate_arena_key("bad space").is_err());
    }

    #[test]
    fn test_shared_arena_materialize_page_aligned_and_cache_hit() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cache = SharedArenaCache::new(tmp.path().to_path_buf());
        let payload = vec![0xAB_u8; 1000];

        let (path1, meta1) = cache
            .get_or_materialize("test_model_v1", payload.len(), |w| w.write_bytes(&payload))
            .expect("materialize");
        assert_eq!(meta1.logical_bytes, 1000);
        assert_eq!(meta1.aligned_bytes, SHARED_ARENA_PAGE_BYTES);
        assert_eq!(
            std::fs::metadata(&path1).expect("stat").len(),
            SHARED_ARENA_PAGE_BYTES as u64
        );

        // Second call must hit cache without invoking writer.
        let mut called = false;
        let (path2, meta2) = cache
            .get_or_materialize("test_model_v1", payload.len(), |_| {
                called = true;
                Ok(())
            })
            .expect("cache hit");
        assert!(!called, "cache hit must not re-run writer");
        assert_eq!(path1, path2);
        assert_eq!(meta1, meta2);
    }
}
