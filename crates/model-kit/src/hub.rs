//! Shared Hugging Face Hub snapshot resolution and validated checkpoint file helpers built on
//! [`tensa_hub`] and [`tensa_core::CheckpointRoot`] (`clade:RFC-159`).
//!
//! Eliminates copy-pasted local-directory checks, legacy cache fallbacks, `CheckpointRoot`
//! file validation, single-vs-sharded safetensors resolution, and download fallback boilerplate
//! across model crates (`tensa-cohere-asr`, `tensa-unlimited-svg`, `tensa-voxcpm`, and future
//! models).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::path::{Path, PathBuf};

use tensa_core::{CheckpointRoot, FileName, RepoPath, ShardIndex};
use tensa_hub::{
    DownloadFilter, HubError, HubOptions, download_exact_files_to_dir, download_repo_files,
    download_sharded_model_files, download_sharded_model_files_blocking,
    find_cached_snapshot_with_legacy, has_complete_weights, is_complete_exact_files,
    repo_cache_dirname, validate_repo_id,
};

use crate::error::{ModelKitError, Result};

/// Returns `true` when `filename` is a companion `.gguf` artifact (`mmproj*`, `dflash*`, or
/// `mtp*`) that should be excluded from main model shard discovery.
#[must_use]
pub fn is_companion_gguf_filename(filename: &str) -> bool {
    let low = filename.to_ascii_lowercase();
    low.ends_with(".gguf")
        && (low.starts_with("mmproj") || low.starts_with("dflash") || low.starts_with("mtp"))
}

/// Splits a sharded GGUF filename (`Foo-00001-of-00002.gguf`) into `(prefix, shard_index, total)`.
fn split_gguf_shard_stem(filename: &str) -> Option<(&str, u32, u32)> {
    let stem = filename
        .strip_suffix(".gguf")
        .or_else(|| filename.strip_suffix(".GGUF"))?;
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_str) = before_of.rsplit_once('-')?;
    if idx_str.len() != 5 || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: u32 = idx_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if idx == 0 || total == 0 || idx > total {
        return None;
    }
    Some((prefix, idx, total))
}

fn has_gguf_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Discovers main `.gguf` model shard paths from a single `.gguf` file or checkpoint directory,
/// automatically excluding companion artifacts (`mmproj*`, `dflash*`, `mtp*`) and enforcing
/// [`CheckpointRoot`] containment for directory scans.
///
/// When `path` is one shard of a split checkpoint (`*-00001-of-0000N.gguf`), sibling shards with
/// the same prefix in the parent directory are discovered and returned in sorted order.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] if `path` does not exist, is not a `.gguf` file, or
/// contains no main `.gguf` shards; returns [`ModelKitError::Hub`] on path traversal or
/// containment failure.
pub fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        if !has_gguf_extension(path) {
            return Err(ModelKitError::InvalidInput(format!(
                "expected .gguf file, got {}",
                path.display()
            )));
        }
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            return Err(ModelKitError::InvalidInput(format!(
                "invalid GGUF file path: {}",
                path.display()
            )));
        };
        if let Some((prefix, _, _)) = split_gguf_shard_stem(fname)
            && let Some(parent) = path.parent()
            && let Ok(root) = CheckpointRoot::open(parent)
            && let Ok(rd) = std::fs::read_dir(root.root())
        {
            let mut names: Vec<FileName> = Vec::new();
            for entry in rd.flatten() {
                let os_name = entry.file_name();
                let Some(name_str) = os_name.to_str() else {
                    continue;
                };
                if split_gguf_shard_stem(name_str).is_some_and(|(pfx, _, _)| pfx == prefix)
                    && let Ok(valid) = FileName::parse(name_str)
                {
                    names.push(valid);
                }
            }
            names.sort();
            let mut siblings = Vec::with_capacity(names.len());
            for name in names {
                if let Ok(Some(resolved)) = root.resolve_optional_file(&name)
                    && resolved.is_file()
                {
                    siblings.push(resolved);
                }
            }
            if !siblings.is_empty() {
                return Ok(siblings);
            }
        }
        return Ok(vec![path.to_path_buf()]);
    }

    if !path.is_dir() {
        return Err(ModelKitError::InvalidInput(format!(
            "GGUF path does not exist: {}",
            path.display()
        )));
    }

    let root = CheckpointRoot::open(path).map_err(|e| HubError::Download(e.to_string()))?;
    let mut names: Vec<FileName> = Vec::new();
    let entries = std::fs::read_dir(root.root()).map_err(|e| HubError::Download(e.to_string()))?;
    for entry in entries {
        let entry = entry.map_err(|e| HubError::Download(e.to_string()))?;
        let os_name = entry.file_name();
        let Some(name_str) = os_name.to_str() else {
            continue;
        };
        if !name_str.to_ascii_lowercase().ends_with(".gguf") || is_companion_gguf_filename(name_str)
        {
            continue;
        }
        let fname = FileName::parse(name_str).map_err(|source| HubError::InvalidPathName {
            context: "gguf shard",
            source,
        })?;
        names.push(fname);
    }
    names.sort();

    let mut shards = Vec::with_capacity(names.len());
    for fname in names {
        if let Some(resolved) = root
            .resolve_optional_file(&fname)
            .map_err(|e| HubError::Download(e.to_string()))?
            .filter(|p| p.is_file())
        {
            shards.push(resolved);
        }
    }
    if shards.is_empty() {
        return Err(ModelKitError::InvalidInput(format!(
            "no main .gguf shards found in {}",
            path.display()
        )));
    }
    Ok(shards)
}

/// Returns `true` when `path` is a `.gguf` file or a directory holding main `.gguf` shards
/// (excluding `mmproj*`/`dflash*`/`mtp*`) without a primary SafeTensors checkpoint.
#[must_use]
pub fn is_gguf_checkpoint_path(path: &Path) -> bool {
    if path.is_file() {
        return has_gguf_extension(path);
    }
    if !path.is_dir() {
        return false;
    }
    if path.join(ShardIndex::SINGLE_FILE_NAME).is_file()
        || path.join(ShardIndex::INDEX_FILE_NAME).is_file()
    {
        return false;
    }
    if path.join("config.json").is_file()
        && let Ok(rd) = std::fs::read_dir(path)
    {
        for entry in rd.flatten() {
            if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.ends_with(".safetensors"))
            {
                return false;
            }
        }
    }
    discover_gguf_shards(path).is_ok_and(|shards| !shards.is_empty())
}

/// Resolves a single required plain filename inside an already-opened [`CheckpointRoot`],
/// rejecting path traversal, escapes outside allowed roots, or missing/non-file entries.
///
/// # Errors
///
/// Returns [`ModelKitError::Hub`] on invalid filename, traversal/escape, or missing file.
pub fn resolve_required_file(root: &CheckpointRoot, dir: &Path, filename: &str) -> Result<PathBuf> {
    let fname = FileName::parse(filename).map_err(|source| HubError::InvalidPathName {
        context: "required checkpoint file",
        source,
    })?;
    let resolved = root
        .resolve_optional_file(&fname)
        .map_err(|e| HubError::Download(e.to_string()))?
        .filter(|p| p.is_file())
        .ok_or_else(|| {
            HubError::Download(format!(
                "missing required model file '{filename}' in {}",
                dir.display()
            ))
        })?;
    Ok(resolved)
}

/// Resolves single-file `model.safetensors` or sharded `model.safetensors.index.json` weight
/// files inside an already-opened [`CheckpointRoot`].
///
/// All shard filenames are validated through [`ShardIndex`] and [`CheckpointRoot`] before
/// returning.
///
/// # Errors
///
/// Returns [`ModelKitError::Hub`] on missing weights, traversal shard names, or missing shards.
pub fn resolve_weight_shards(root: &CheckpointRoot, dir: &Path) -> Result<Vec<PathBuf>> {
    let single_name = FileName::parse(ShardIndex::SINGLE_FILE_NAME).map_err(|source| {
        HubError::InvalidPathName {
            context: ShardIndex::SINGLE_FILE_NAME,
            source,
        }
    })?;
    if let Some(single) = root
        .resolve_optional_file(&single_name)
        .map_err(|e| HubError::Download(e.to_string()))?
        .filter(|p| p.is_file())
    {
        return Ok(vec![single]);
    }
    let Some(index) = ShardIndex::load_in(root).map_err(|e| HubError::Download(e.to_string()))?
    else {
        return Err(ModelKitError::Hub(HubError::Download(format!(
            "no {} or {} found in {}",
            ShardIndex::SINGLE_FILE_NAME,
            ShardIndex::INDEX_FILE_NAME,
            dir.display()
        ))));
    };
    let unique_shards = index.into_unique_shards();
    let mut paths = Vec::with_capacity(unique_shards.len());
    for shard in unique_shards {
        let resolved = root
            .resolve_optional_file(&shard)
            .map_err(|e| HubError::Download(e.to_string()))?
            .filter(|p| p.is_file())
            .ok_or_else(|| {
                HubError::Download(format!(
                    "missing shard file {}",
                    shard.join_to(dir).display()
                ))
            })?;
        paths.push(resolved);
    }
    Ok(paths)
}

/// Searches a direct local directory first and then the Hugging Face Hub cache (including
/// optional read-only legacy subdirectories) for a snapshot satisfying `is_complete`.
#[must_use]
pub fn find_local_model_dir<F>(
    model_spec: &str,
    cache_dir: &Path,
    revision: &str,
    legacy_subdirs: &[&str],
    is_complete: F,
) -> Option<PathBuf>
where
    F: Fn(&Path) -> bool,
{
    let as_path = Path::new(model_spec);
    if as_path.is_dir() && is_complete(as_path) {
        return Some(as_path.to_path_buf());
    }
    find_cached_snapshot_with_legacy(cache_dir, model_spec, revision, legacy_subdirs, is_complete)
}

/// Resolves a sharded-or-single-file Hugging Face model asynchronously: checks local directory,
/// checks local HF cache (plus optional `legacy_subdirs`), validates `repo_id`, and downloads
/// missing `base_files` + `.safetensors` weights via [`tensa_hub::download_sharded_model_files`].
///
/// # Errors
///
/// Returns [`ModelKitError::Hub`] on invalid repo IDs, traversal shard indexes, offline mode, or
/// network/filesystem failures.
pub async fn ensure_sharded_model(
    model_spec: &str,
    base_files: &[&str],
    legacy_subdirs: &[&str],
    opts: &HubOptions,
) -> Result<PathBuf> {
    let cache_dir = opts.resolved_cache_dir();
    if !opts.check_updates
        && let Some(dir) = find_local_model_dir(
            model_spec,
            &cache_dir,
            &opts.revision,
            legacy_subdirs,
            |d| is_complete_exact_files(d, base_files) && has_complete_weights(d),
        )
    {
        return Ok(dir);
    }
    validate_repo_id(model_spec)?;
    let downloaded = download_sharded_model_files(model_spec, base_files, opts).await?;
    Ok(downloaded.model_dir)
}

/// Synchronous wrapper matching [`ensure_sharded_model`] via
/// [`tensa_hub::download_sharded_model_files_blocking`].
///
/// # Errors
///
/// Returns [`ModelKitError::Hub`] on validation, offline mode, or download failures.
pub fn ensure_sharded_model_blocking(
    model_spec: &str,
    base_files: &[&str],
    legacy_subdirs: &[&str],
    opts: &HubOptions,
) -> Result<PathBuf> {
    let cache_dir = opts.resolved_cache_dir();
    if !opts.check_updates
        && let Some(dir) = find_local_model_dir(
            model_spec,
            &cache_dir,
            &opts.revision,
            legacy_subdirs,
            |d| is_complete_exact_files(d, base_files) && has_complete_weights(d),
        )
    {
        return Ok(dir);
    }
    validate_repo_id(model_spec)?;
    let downloaded = download_sharded_model_files_blocking(model_spec, base_files, opts)?;
    Ok(downloaded.model_dir)
}

/// Resolves a fixed set of `required_files` asynchronously: checks local directory, checks local
/// HF cache (plus optional `legacy_subdirs`), then downloads via canonical
/// [`tensa_hub::download_repo_files`] (`snapshots/<sha>` + `blobs/`) with automatic fallback to
/// [`tensa_hub::download_exact_files_to_dir`] (`snapshots/main`) for minimal mirrors lacking
/// `/api/models/`.
///
/// # Errors
///
/// Returns [`ModelKitError::Hub`] on validation, offline mode, or download failures.
pub async fn ensure_exact_files_model(
    model_spec: &str,
    required_files: &[&str],
    legacy_subdirs: &[&str],
    opts: &HubOptions,
) -> Result<PathBuf> {
    let cache_dir = opts.resolved_cache_dir();
    if !opts.check_updates
        && let Some(dir) = find_local_model_dir(
            model_spec,
            &cache_dir,
            &opts.revision,
            legacy_subdirs,
            |d| is_complete_exact_files(d, required_files),
        )
    {
        return Ok(dir);
    }
    validate_repo_id(model_spec)?;

    if let Ok(downloaded) = download_repo_files(
        model_spec,
        &cache_dir,
        opts,
        DownloadFilter::ExactFiles(required_files),
    )
    .await
    {
        return Ok(downloaded.snapshot_dir);
    }

    let target_dir = cache_dir
        .join(repo_cache_dirname(model_spec))
        .join("snapshots")
        .join("main");
    let specs: Vec<(&str, RepoPath, u64)> = required_files
        .iter()
        .map(|f| {
            let rp = RepoPath::parse(f).map_err(|source| HubError::InvalidPathName {
                context: "required_files",
                source,
            })?;
            Ok((*f, rp, 0))
        })
        .collect::<std::result::Result<_, HubError>>()?;
    download_exact_files_to_dir(model_spec, &specs, &target_dir, opts, |_, _, _| {}).await?;
    Ok(target_dir)
}
