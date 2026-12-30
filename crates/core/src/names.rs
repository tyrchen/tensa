//! Validated external file/repository path primitives, checkpoint symlink boundaries, and the
//! single canonical `safetensors` shard index type (`clade:RFC-159`).
//!
//! External filenames coming from `model.safetensors.index.json`, model manifests, remote
//! Hugging Face file lists, or cached `refs/main` pointers are untrusted input. Constructing
//! [`FileName`] or [`RepoPath`] validates once at the deserialization/parse boundary so
//! downstream callers can never join traversal segments (`..`), absolute paths, backslashes, or
//! control characters onto a local root directory.
#![forbid(unsafe_code)]

use std::{
    borrow::Borrow,
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    str::FromStr,
};

use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::{
    error::{BackendError, Result},
    weights::allowed_checkpoint_roots,
};

/// Maximum UTF-8 byte length allowed for a [`RepoPath`].
pub const MAX_REPO_PATH_BYTES: usize = 1024;

/// Maximum UTF-8 byte length allowed for a single path segment (and therefore a [`FileName`]).
pub const MAX_PATH_SEGMENT_BYTES: usize = 255;

/// Maximum byte size accepted when reading `model.safetensors.index.json` (16 MiB).
pub const MAX_SHARD_INDEX_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum number of bytes shown in error diagnostics before truncating with `"..."`.
const MAX_ERROR_NAME_BYTES: usize = 200;

/// Kind of validated name that failed parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathNameKind {
    /// A plain single-segment file name ([`FileName`]).
    FileName,
    /// A `/`-delimited relative repository path ([`RepoPath`]).
    RepoPath,
}

impl fmt::Display for PathNameKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileName => f.write_str("file name"),
            Self::RepoPath => f.write_str("path"),
        }
    }
}

/// Specific validation rule violated when constructing [`FileName`] or [`RepoPath`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PathNameErrorKind {
    /// Input string was empty.
    #[error("must not be empty")]
    Empty,

    /// Input exceeded the maximum byte length.
    #[error("exceeds maximum length of {max_bytes} bytes")]
    TooLong {
        /// Inclusive byte limit.
        max_bytes: usize,
    },

    /// One `/` segment exceeded [`MAX_PATH_SEGMENT_BYTES`].
    #[error("path segment exceeds maximum length of {max_bytes} bytes")]
    SegmentTooLong {
        /// Inclusive byte limit.
        max_bytes: usize,
    },

    /// Input had a leading `/`, trailing `/`, or consecutive `//`.
    #[error("empty path segment (leading, trailing, or consecutive '/') is not allowed")]
    EmptySegment,

    /// Input contained a `.` or `..` traversal segment.
    #[error("{segment:?} is not allowed")]
    RelativeSegment {
        /// Offending segment literal (`"."` or `".."`).
        segment: &'static str,
    },

    /// Input contained a backslash (`\`).
    #[error("'\\\\' is not allowed")]
    Backslash,

    /// Input contained NUL or another Unicode control character.
    #[error("control characters (including NUL) are not allowed")]
    ControlChar,

    /// [`FileName`] input contained a `/` path separator.
    #[error("must be a plain file name")]
    NotPlainFileName,
}

/// Validation failure returned by [`FileName`] and [`RepoPath`] constructors.
///
/// The offending name is formatted with `{:?}` and truncated to at most 200 UTF-8 bytes so
/// untrusted control characters or huge strings cannot corrupt terminal output or logs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invalid {kind} {quoted_name}: {reason}")]
pub struct PathNameError {
    /// Whether validation targeted a [`FileName`] or a [`RepoPath`].
    pub kind: PathNameKind,
    /// Debug-escaped, length-bounded rendering of the offending input.
    pub quoted_name: String,
    /// Underlying rule violation.
    #[source]
    pub reason: PathNameErrorKind,
}

impl PathNameError {
    fn new(kind: PathNameKind, raw: &str, reason: PathNameErrorKind) -> Self {
        Self {
            kind,
            quoted_name: format_escaped_name(raw),
            reason,
        }
    }
}

/// Formats an untrusted name safely using `{:?}` after truncating to at most
/// [`MAX_ERROR_NAME_BYTES`] UTF-8 bytes on a character boundary.
#[must_use]
pub fn format_escaped_name(raw: &str) -> String {
    if raw.len() <= MAX_ERROR_NAME_BYTES {
        return format!("{raw:?}");
    }
    let mut end = MAX_ERROR_NAME_BYTES;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    let truncated = &raw[..end];
    format!("{truncated:?}...")
}

fn validate_raw_common(
    raw: &str,
    kind: PathNameKind,
    max_bytes: usize,
) -> std::result::Result<(), PathNameError> {
    if raw.is_empty() {
        return Err(PathNameError::new(kind, raw, PathNameErrorKind::Empty));
    }
    if raw.len() > max_bytes {
        return Err(PathNameError::new(
            kind,
            raw,
            PathNameErrorKind::TooLong { max_bytes },
        ));
    }
    if raw.chars().any(char::is_control) {
        return Err(PathNameError::new(
            kind,
            raw,
            PathNameErrorKind::ControlChar,
        ));
    }
    if raw.contains('\\') {
        return Err(PathNameError::new(kind, raw, PathNameErrorKind::Backslash));
    }
    Ok(())
}

/// Validated single-segment plain file name (1..=255 UTF-8 bytes).
///
/// Rejects empty strings, `.`, `..`, `/`, `\`, NUL, and all Unicode control characters.
/// Suitable for safetensors shard filenames, manifest weight names, and `refs/main` targets.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct FileName(String);

impl FileName {
    /// Parses and validates a plain single-segment file name.
    ///
    /// # Errors
    /// Returns [`PathNameError`] if `raw` violates any [`FileName`] invariant.
    pub fn parse(raw: &str) -> std::result::Result<Self, PathNameError> {
        validate_raw_common(raw, PathNameKind::FileName, MAX_PATH_SEGMENT_BYTES)?;
        if raw.contains('/') {
            return Err(PathNameError::new(
                PathNameKind::FileName,
                raw,
                PathNameErrorKind::NotPlainFileName,
            ));
        }
        if raw == "." {
            return Err(PathNameError::new(
                PathNameKind::FileName,
                raw,
                PathNameErrorKind::RelativeSegment { segment: "." },
            ));
        }
        if raw == ".." {
            return Err(PathNameError::new(
                PathNameKind::FileName,
                raw,
                PathNameErrorKind::RelativeSegment { segment: ".." },
            ));
        }
        Ok(Self(raw.to_owned()))
    }

    /// Returns the validated file name as `&str`.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes `self` and returns the inner `String`.
    #[inline]
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }

    /// Joins this validated file name directly onto `root` without touching the filesystem.
    ///
    /// Use for write destinations; use [`Self::resolve_in`] or [`CheckpointRoot::resolve_file`]
    /// when reading existing files to enforce symlink root containment.
    #[inline]
    #[must_use]
    pub fn join_to(&self, root: &Path) -> PathBuf {
        root.join(&self.0)
    }

    /// Joins this file name onto `root` and enforces PR #218 checkpoint symlink containment
    /// ([`allowed_checkpoint_roots`]).
    ///
    /// # Errors
    /// Returns [`BackendError`] if `root` or the target cannot be canonicalized, if the target is
    /// a dangling symlink, or if it escapes [`allowed_checkpoint_roots`].
    pub fn resolve_in(&self, root: &Path) -> Result<PathBuf> {
        CheckpointRoot::open(root)?.resolve_file(self)
    }
}

impl TryFrom<String> for FileName {
    type Error = PathNameError;

    fn try_from(value: String) -> std::result::Result<Self, Self::Error> {
        // Validate in place, then reuse the owned allocation.
        let _ = Self::parse(&value)?;
        Ok(Self(value))
    }
}

impl TryFrom<&str> for FileName {
    type Error = PathNameError;

    fn try_from(value: &str) -> std::result::Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl FromStr for FileName {
    type Err = PathNameError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl From<FileName> for String {
    fn from(value: FileName) -> Self {
        value.0
    }
}

impl From<FileName> for RepoPath {
    fn from(value: FileName) -> Self {
        Self(value.0)
    }
}

impl AsRef<str> for FileName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl AsRef<Path> for FileName {
    fn as_ref(&self) -> &Path {
        Path::new(&self.0)
    }
}

impl Borrow<str> for FileName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for FileName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated `/`-delimited relative repository path (1..=1024 UTF-8 bytes, each segment 1..=255
/// bytes).
///
/// Rejects empty strings, leading/trailing/consecutive `/`, `.`, `..`, `\`, NUL, and all Unicode
/// control characters. Valid characters such as spaces, CJK, `#`, or `?` are preserved and must
/// be encoded segment-by-segment via [`Self::segments`] when building URLs.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RepoPath(String);

impl RepoPath {
    /// Parses and validates a relative `/`-delimited repository path.
    ///
    /// # Errors
    /// Returns [`PathNameError`] if `raw` violates any [`RepoPath`] invariant.
    pub fn parse(raw: &str) -> std::result::Result<Self, PathNameError> {
        validate_raw_common(raw, PathNameKind::RepoPath, MAX_REPO_PATH_BYTES)?;
        for seg in raw.split('/') {
            if seg.is_empty() {
                return Err(PathNameError::new(
                    PathNameKind::RepoPath,
                    raw,
                    PathNameErrorKind::EmptySegment,
                ));
            }
            if seg.len() > MAX_PATH_SEGMENT_BYTES {
                return Err(PathNameError::new(
                    PathNameKind::RepoPath,
                    raw,
                    PathNameErrorKind::SegmentTooLong {
                        max_bytes: MAX_PATH_SEGMENT_BYTES,
                    },
                ));
            }
            if seg == "." {
                return Err(PathNameError::new(
                    PathNameKind::RepoPath,
                    raw,
                    PathNameErrorKind::RelativeSegment { segment: "." },
                ));
            }
            if seg == ".." {
                return Err(PathNameError::new(
                    PathNameKind::RepoPath,
                    raw,
                    PathNameErrorKind::RelativeSegment { segment: ".." },
                ));
            }
        }
        Ok(Self(raw.to_owned()))
    }

    /// Returns the validated relative path as `&str`.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes `self` and returns the inner `String`.
    #[inline]
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }

    /// Iterates over the validated `/` segments for segment-wise URL encoding.
    #[inline]
    pub fn segments(&self) -> std::str::Split<'_, char> {
        self.0.split('/')
    }

    /// Returns the final filename segment of this repository path.
    #[inline]
    #[must_use]
    pub fn file_name(&self) -> &str {
        self.0.rsplit('/').next().unwrap_or(&self.0)
    }

    /// Returns the number of subdirectory levels above the file (`0` for a top-level file).
    #[inline]
    #[must_use]
    pub fn subdir_depth(&self) -> usize {
        self.0.matches('/').count()
    }

    /// Joins this validated relative path onto `root` without touching the filesystem.
    #[inline]
    #[must_use]
    pub fn join_to(&self, root: &Path) -> PathBuf {
        let mut out = root.to_path_buf();
        for seg in self.segments() {
            out.push(seg);
        }
        out
    }

    /// Joins this relative path onto `root` and enforces PR #218 checkpoint symlink containment
    /// ([`allowed_checkpoint_roots`]).
    ///
    /// # Errors
    /// Returns [`BackendError`] if `root` or the target cannot be canonicalized, if the target is
    /// a dangling symlink, or if it escapes [`allowed_checkpoint_roots`].
    pub fn resolve_in(&self, root: &Path) -> Result<PathBuf> {
        CheckpointRoot::open(root)?.resolve_path(self)
    }
}

impl TryFrom<String> for RepoPath {
    type Error = PathNameError;

    fn try_from(value: String) -> std::result::Result<Self, Self::Error> {
        let _ = Self::parse(&value)?;
        Ok(Self(value))
    }
}

impl TryFrom<&str> for RepoPath {
    type Error = PathNameError;

    fn try_from(value: &str) -> std::result::Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl FromStr for RepoPath {
    type Err = PathNameError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl From<RepoPath> for String {
    fn from(value: RepoPath) -> Self {
        value.0
    }
}

impl AsRef<str> for RepoPath {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl AsRef<Path> for RepoPath {
    fn as_ref(&self) -> &Path {
        Path::new(&self.0)
    }
}

impl Borrow<str> for RepoPath {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RepoPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Pre-computed checkpoint directory root and its PR #218 [`allowed_checkpoint_roots`].
///
/// Compute once per checkpoint directory and reuse across index and shard lookups so multi-shard
/// loaders avoid repeated `canonicalize()` calls while uniformly checking dangling symlinks and
/// root containment on every file (including `model.safetensors.index.json` itself).
#[derive(Debug, Clone)]
pub struct CheckpointRoot {
    root: PathBuf,
    allowed_roots: Vec<PathBuf>,
}

impl CheckpointRoot {
    /// Canonicalizes `model_dir` and computes its allowed Hugging Face symlink target roots.
    ///
    /// # Errors
    /// Returns [`BackendError::Io`] if `model_dir` does not exist or cannot be canonicalized.
    pub fn open(model_dir: &Path) -> Result<Self> {
        let allowed_roots = allowed_checkpoint_roots(model_dir)?;
        Ok(Self {
            root: model_dir.to_path_buf(),
            allowed_roots,
        })
    }

    /// Original checkpoint directory path passed to [`Self::open`].
    #[inline]
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Canonicalized roots permitted as symlink destinations for files inside this checkpoint.
    #[inline]
    #[must_use]
    pub fn allowed_roots(&self) -> &[PathBuf] {
        &self.allowed_roots
    }

    /// Resolves a validated [`FileName`] inside this checkpoint root, enforcing dangling-symlink
    /// diagnostics and [`allowed_checkpoint_roots`] containment.
    ///
    /// # Errors
    /// Returns [`BackendError`] if the file is missing, dangling, or resolves outside allowed
    /// checkpoint roots.
    pub fn resolve_file(&self, name: &FileName) -> Result<PathBuf> {
        let joined = name.join_to(&self.root);
        resolve_joined_within_roots(
            &joined,
            &self.allowed_roots,
            &format!("file {}", format_escaped_name(name.as_str())),
            "CheckpointRoot::resolve",
        )
    }

    /// Resolves a validated [`RepoPath`] inside this checkpoint root, enforcing dangling-symlink
    /// diagnostics and [`allowed_checkpoint_roots`] containment.
    ///
    /// # Errors
    /// Returns [`BackendError`] if the file is missing, dangling, or resolves outside allowed
    /// checkpoint roots.
    pub fn resolve_path(&self, path: &RepoPath) -> Result<PathBuf> {
        let joined = path.join_to(&self.root);
        resolve_joined_within_roots(
            &joined,
            &self.allowed_roots,
            &format!("path {}", format_escaped_name(path.as_str())),
            "CheckpointRoot::resolve",
        )
    }

    /// Resolves an optional [`FileName`] inside this checkpoint root.
    ///
    /// Returns `Ok(None)` when the path does not exist and is not a dangling symlink; returns an
    /// error if it is a dangling symlink or resolves outside allowed checkpoint roots.
    ///
    /// # Errors
    /// Returns [`BackendError`] on dangling symlinks, symlink loops, I/O errors, or escapes.
    #[allow(clippy::disallowed_methods)]
    pub fn resolve_optional_file(&self, name: &FileName) -> Result<Option<PathBuf>> {
        let joined = name.join_to(&self.root);
        reject_dangling_symlink(&joined, "CheckpointRoot::resolve")?;
        if !joined.try_exists()? {
            return Ok(None);
        }
        canonicalize_within_roots(
            &joined,
            &self.allowed_roots,
            &format!("file {}", format_escaped_name(name.as_str())),
            "CheckpointRoot::resolve",
        )
        .map(Some)
    }

    pub(crate) fn resolve_file_with_kernel(
        &self,
        name: &FileName,
        description: &str,
        kernel: &'static str,
    ) -> Result<PathBuf> {
        let joined = name.join_to(&self.root);
        resolve_joined_within_roots(&joined, &self.allowed_roots, description, kernel)
    }

    #[allow(clippy::disallowed_methods)]
    pub(crate) fn resolve_optional_file_with_kernel(
        &self,
        name: &FileName,
        description: &str,
        kernel: &'static str,
    ) -> Result<Option<PathBuf>> {
        let joined = name.join_to(&self.root);
        reject_dangling_symlink(&joined, kernel)?;
        if !joined.try_exists()? {
            return Ok(None);
        }
        canonicalize_within_roots(&joined, &self.allowed_roots, description, kernel).map(Some)
    }
}

/// Canonical `model.safetensors.index.json` schema shared across the entire workspace
/// (`clade:RFC-159`).
///
/// Every shard filename in `weight_map` is validated as a [`FileName`] during JSON
/// deserialization, and an empty `weight_map` is rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ShardIndex {
    /// Mapping from tensor name to its validated single-segment shard [`FileName`].
    pub weight_map: BTreeMap<String, FileName>,
}

#[derive(Debug, Deserialize)]
struct RawShardIndex {
    weight_map: BTreeMap<String, FileName>,
}

impl<'de> Deserialize<'de> for ShardIndex {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = RawShardIndex::deserialize(deserializer)?;
        if raw.weight_map.is_empty() {
            return Err(serde::de::Error::custom(
                "model.safetensors.index.json: weight_map must not be empty",
            ));
        }
        Ok(Self {
            weight_map: raw.weight_map,
        })
    }
}

impl ShardIndex {
    /// Canonical index filename (`"model.safetensors.index.json"`).
    pub const INDEX_FILE_NAME: &'static str = "model.safetensors.index.json";

    /// Canonical single-file checkpoint name (`"model.safetensors"`).
    pub const SINGLE_FILE_NAME: &'static str = "model.safetensors";

    /// Parses a [`ShardIndex`] from a JSON string, validating every shard [`FileName`] and
    /// ensuring `weight_map` is non-empty.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] on malformed JSON, empty `weight_map`, or invalid shard
    /// filenames.
    pub fn from_json_str(raw: &str) -> std::result::Result<Self, serde_json::Error> {
        serde_json::from_str(raw)
    }

    /// Parses a [`ShardIndex`] from JSON bytes, validating every shard [`FileName`] and ensuring
    /// `weight_map` is non-empty.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] on malformed JSON, empty `weight_map`, or invalid shard
    /// filenames.
    pub fn from_json_slice(raw: &[u8]) -> std::result::Result<Self, serde_json::Error> {
        serde_json::from_slice(raw)
    }

    /// Reads and parses a [`ShardIndex`] from `path` with a [`MAX_SHARD_INDEX_BYTES`] cap.
    ///
    /// # Errors
    /// Returns [`BackendError`] if reading fails, the file exceeds [`MAX_SHARD_INDEX_BYTES`], or
    /// JSON validation fails.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        Self::load_with_bytes_from_path(path, "ShardIndex::load").map(|(idx, _)| idx)
    }

    /// Loads `model.safetensors.index.json` inside `root` (verifying symlink containment and
    /// [`MAX_SHARD_INDEX_BYTES`]), returning `Ok(None)` when the index file is absent.
    ///
    /// # Errors
    /// Returns [`BackendError`] on dangling symlinks, root escapes, oversized files, or invalid
    /// JSON / shard names.
    pub fn load_in(root: &CheckpointRoot) -> Result<Option<Self>> {
        Self::load_with_bytes_in(root).map(|opt| opt.map(|(idx, _)| idx))
    }

    /// Same as [`Self::load_in`], also returning the raw JSON bytes (for checkpoint mergers that
    /// copy the index verbatim to a staged output directory).
    ///
    /// # Errors
    /// Returns [`BackendError`] on dangling symlinks, root escapes, oversized files, or invalid
    /// JSON / shard names.
    pub fn load_with_bytes_in(root: &CheckpointRoot) -> Result<Option<(Self, Vec<u8>)>> {
        Self::load_with_bytes_in_kernel(root, "ShardIndex::load")
    }

    pub(crate) fn load_with_bytes_in_kernel(
        root: &CheckpointRoot,
        kernel: &'static str,
    ) -> Result<Option<(Self, Vec<u8>)>> {
        let index_name =
            FileName::parse(Self::INDEX_FILE_NAME).map_err(|e| BackendError::InvalidArgs {
                kernel,
                reason: e.to_string(),
            })?;
        let Some(canonical_index) =
            root.resolve_optional_file_with_kernel(&index_name, Self::INDEX_FILE_NAME, kernel)?
        else {
            return Ok(None);
        };
        Self::load_with_bytes_from_path(&canonical_index, kernel).map(Some)
    }

    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    fn load_with_bytes_from_path(path: &Path, kernel: &'static str) -> Result<(Self, Vec<u8>)> {
        let file = File::open(path)?;
        let limit = MAX_SHARD_INDEX_BYTES.saturating_add(1);
        let mut bytes = Vec::new();
        file.take(limit).read_to_end(&mut bytes)?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_SHARD_INDEX_BYTES {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "model.safetensors.index.json exceeds {MAX_SHARD_INDEX_BYTES} byte safety cap"
                ),
            });
        }
        let parsed = Self::from_json_slice(&bytes).map_err(|e| BackendError::InvalidArgs {
            kernel,
            reason: format!("model.safetensors.index.json: {e}"),
        })?;
        Ok((parsed, bytes))
    }

    /// Returns the deduplicated, deterministically sorted set of shard [`FileName`]s.
    #[must_use]
    pub fn unique_shards(&self) -> BTreeSet<FileName> {
        self.weight_map.values().cloned().collect()
    }

    /// Consumes `self` and returns the deduplicated, deterministically sorted set of shard
    /// [`FileName`]s.
    #[must_use]
    pub fn into_unique_shards(self) -> BTreeSet<FileName> {
        self.weight_map.into_values().collect()
    }
}

#[allow(clippy::disallowed_methods)]
pub(crate) fn canonicalize_within_roots(
    path: &Path,
    allowed_roots: &[PathBuf],
    description: &str,
    kernel: &'static str,
) -> Result<PathBuf> {
    let canonical = std::fs::canonicalize(path)?;
    if !allowed_roots.iter().any(|root| canonical.starts_with(root)) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("{description} resolves outside allowed checkpoint roots"),
        });
    }
    Ok(canonical)
}

/// Names the link and its missing target when `path` is a symlink to a missing file, such as a
/// Hugging Face Hub cache snapshot whose blob was pruned (following multi-hop shared-blob chains
/// so the broken hop is reported). Propagates resolution errors such as symlink loops (`ELOOP`).
#[allow(clippy::disallowed_methods)]
pub(crate) fn reject_dangling_symlink(path: &Path, kernel: &'static str) -> Result<()> {
    const MAX_SYMLINK_HOPS: usize = 40;

    let Ok(target) = std::fs::read_link(path) else {
        return Ok(());
    };
    if path.try_exists()? {
        return Ok(());
    }

    let mut cur = path.to_path_buf();
    let mut missing_target = target;
    for _ in 0..MAX_SYMLINK_HOPS {
        let next = if missing_target.is_absolute() {
            missing_target.clone()
        } else {
            cur.parent()
                .map_or_else(|| missing_target.clone(), |p| p.join(&missing_target))
        };
        match std::fs::read_link(&next) {
            Ok(next_target) => {
                cur = next;
                missing_target = next_target;
            }
            Err(_) => break,
        }
    }

    Err(BackendError::InvalidArgs {
        kernel,
        reason: format!(
            "`{}` is a dangling symlink: its target `{}` does not exist",
            path.display(),
            missing_target.display()
        ),
    })
}

fn resolve_joined_within_roots(
    joined: &Path,
    allowed_roots: &[PathBuf],
    description: &str,
    kernel: &'static str,
) -> Result<PathBuf> {
    reject_dangling_symlink(joined, kernel)?;
    canonicalize_within_roots(joined, allowed_roots, description, kernel)
}

#[cfg(test)]
mod tests {
    use std::path::{Component, Path};

    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_should_accept_valid_file_names() {
        let valid = [
            "model.safetensors",
            "model-00001-of-00002.safetensors",
            "a..b",
            "a..safetensors",
            "..hidden",
            "hidden..",
            ".gitignore",
            "中文模型.safetensors",
            "model with spaces #1?.safetensors",
            "local",
        ];
        for raw in valid {
            let parsed =
                FileName::parse(raw).unwrap_or_else(|e| panic!("expected `{raw}` ok: {e}"));
            assert_eq!(parsed.as_str(), raw);
            let from_json: FileName =
                serde_json::from_str(&serde_json::to_string(raw).unwrap()).unwrap();
            assert_eq!(from_json, parsed);
        }
    }

    #[test]
    fn test_should_reject_invalid_file_names() {
        let too_long = "a".repeat(MAX_PATH_SEGMENT_BYTES + 1);
        let invalid: &[(&str, &str)] = &[
            ("", "must not be empty"),
            (".", "\".\" is not allowed"),
            ("..", "\"..\" is not allowed"),
            ("../x", "must be a plain file name"),
            ("a/b", "must be a plain file name"),
            ("/etc/passwd", "must be a plain file name"),
            ("a\\b", "'\\\\' is not allowed"),
            ("a\0b", "control characters"),
            ("a\nb", "control characters"),
            ("a\rb", "control characters"),
            ("a\tb", "control characters"),
            ("a\x1bb", "control characters"),
            (&too_long, "exceeds maximum length"),
        ];
        for (raw, expected_substr) in invalid {
            let err = FileName::parse(raw).expect_err(&format!("expected `{raw:?}` to fail"));
            let msg = err.to_string();
            assert!(
                msg.contains(expected_substr),
                "input {raw:?}: expected `{expected_substr}` in `{msg}`"
            );
            let json = serde_json::to_string(raw).unwrap();
            assert!(serde_json::from_str::<FileName>(&json).is_err());
        }
    }

    #[test]
    fn test_should_accept_valid_repo_paths() {
        let valid = [
            "config.json",
            "alignment_tokenizer/tokenizer.json",
            "a/b/c/model.safetensors",
            "dir/a..b.safetensors",
            "中文目录/带空格 文件 #1.json",
            &"a".repeat(MAX_PATH_SEGMENT_BYTES),
        ];
        for raw in valid {
            let parsed =
                RepoPath::parse(raw).unwrap_or_else(|e| panic!("expected `{raw}` ok: {e}"));
            assert_eq!(parsed.as_str(), raw);
            let segments: Vec<&str> = parsed.segments().collect();
            assert_eq!(segments.join("/"), raw);
        }
    }

    #[test]
    fn test_should_reject_invalid_repo_paths() {
        let too_long_total = format!(
            "{}/{}/{}/{}/{}",
            "a".repeat(250),
            "b".repeat(250),
            "c".repeat(250),
            "d".repeat(250),
            "e".repeat(30)
        );
        let too_long_seg = format!("dir/{}", "a".repeat(MAX_PATH_SEGMENT_BYTES + 1));
        let invalid: &[(&str, &str)] = &[
            ("", "must not be empty"),
            (".", "\".\" is not allowed"),
            ("..", "\"..\" is not allowed"),
            ("../x", "\"..\" is not allowed"),
            ("a/../x", "\"..\" is not allowed"),
            ("a/./x", "\".\" is not allowed"),
            ("a//b", "empty path segment"),
            ("/abs/path", "empty path segment"),
            ("trailing/", "empty path segment"),
            ("a\\b", "'\\\\' is not allowed"),
            ("a\0b", "control characters"),
            ("a/\nb", "control characters"),
            (&too_long_total, "exceeds maximum length"),
            (&too_long_seg, "path segment exceeds maximum length"),
        ];
        for (raw, expected_substr) in invalid {
            let err = RepoPath::parse(raw).expect_err(&format!("expected `{raw:?}` to fail"));
            let msg = err.to_string();
            assert!(
                msg.contains(expected_substr),
                "input {raw:?}: expected `{expected_substr}` in `{msg}`"
            );
            let json = serde_json::to_string(raw).unwrap();
            assert!(serde_json::from_str::<RepoPath>(&json).is_err());
        }
    }

    #[test]
    fn test_should_truncate_and_escape_long_error_names() {
        let huge = format!("evil\x1b[31m{}", "x".repeat(500));
        let err = FileName::parse(&huge).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("..."));
        assert!(!msg.contains('\x1b'));
    }

    #[test]
    fn test_should_reject_empty_and_traversal_shard_index() {
        let empty = r#"{"weight_map": {}}"#;
        assert!(ShardIndex::from_json_str(empty).is_err());

        let traversal = r#"{"weight_map": {"w": "../evil.safetensors"}}"#;
        let err = ShardIndex::from_json_str(traversal).unwrap_err();
        assert!(err.to_string().contains("must be a plain file name"));

        let nested = r#"{"weight_map": {"w": "sub/model.safetensors"}}"#;
        assert!(ShardIndex::from_json_str(nested).is_err());

        let ok = r#"{"weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors", "c": "model-00001.safetensors"}}"#;
        let parsed = ShardIndex::from_json_str(ok).unwrap();
        let shards: Vec<String> = parsed
            .unique_shards()
            .into_iter()
            .map(FileName::into_string)
            .collect();
        assert_eq!(
            shards,
            vec!["model-00001.safetensors", "model-00002.safetensors"]
        );
    }

    proptest! {
        #[test]
        fn prop_any_valid_repo_path_stays_strictly_under_root(raw in ".*") {
            if let Ok(rp) = RepoPath::parse(&raw) {
                let root = Path::new("/tmp/tensa-prop-root");
                let joined = rp.join_to(root);
                prop_assert!(joined.starts_with(root));
                prop_assert_ne!(joined.as_path(), root);
                let rel = joined.strip_prefix(root).unwrap();
                prop_assert!(rel.components().all(|c| matches!(c, Component::Normal(_))));
            }
        }

        #[test]
        fn prop_any_valid_file_name_is_single_normal_component(raw in ".*") {
            if let Ok(fname) = FileName::parse(&raw) {
                let root = Path::new("/tmp/tensa-prop-root");
                let joined = fname.join_to(root);
                prop_assert_eq!(joined.parent(), Some(root));
                let rel = joined.strip_prefix(root).unwrap();
                let comps: Vec<_> = rel.components().collect();
                prop_assert_eq!(comps.len(), 1);
                prop_assert!(matches!(comps[0], Component::Normal(_)));
            }
        }
    }
}
