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
