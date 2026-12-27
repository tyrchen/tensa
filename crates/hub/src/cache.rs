//! Hugging Face Hub cache lookup, snapshot completeness checks, and `blobs/` symlink management
//! (`clade:RFC-159`).
#![forbid(unsafe_code)]

use std::{
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

use tensa_core::{CheckpointRoot, FileName, RepoPath, ShardIndex};

use crate::validate::{
    Result, read_validated_ref, repo_cache_dirname, validate_repo_id, validate_revision,
    validate_snapshot_sha,
};

/// Returns `true` when `dir` holds either a non-empty `model.safetensors` or a valid
/// `model.safetensors.index.json` whose referenced shard [`FileName`]s all exist inside allowed
/// checkpoint roots and are non-empty files.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn has_complete_weights(dir: &Path) -> bool {
    let Ok(root) = CheckpointRoot::open(dir) else {
        return false;
    };
    if let Ok(single_name) = FileName::parse(ShardIndex::SINGLE_FILE_NAME) {
        match root.resolve_optional_file(&single_name) {
            Ok(Some(p)) if fs::metadata(&p).is_ok_and(|m| m.is_file() && m.len() > 0) => {
                return true;
            }
            Err(_) => return false,
            Ok(_) => {}
        }
    }
    match ShardIndex::load_in(&root) {
        Ok(Some(index)) => index.into_unique_shards().into_iter().all(|shard| {
            root.resolve_file(&shard)
                .ok()
                .and_then(|p| fs::metadata(p).ok())
                .is_some_and(|m| m.is_file() && m.len() > 0)
        }),
        Ok(None) | Err(_) => false,
    }
}

/// Returns `true` when `dir` holds a complete standard Hugging Face model snapshot (`config.json`
/// plus validated single-file or sharded `.safetensors` weights).
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn is_complete_model_snapshot(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    // Strands Decider v2 checkpoints ship `readout.safetensors` alongside `decision_config.json`;
    // treat a snapshot that has `readout.safetensors` without `decision_config.json` as incomplete
    // so `tensa pull` fetches the missing metadata file while reusing existing weight blobs.
    if dir.join("readout.safetensors").is_file() && !dir.join("decision_config.json").is_file() {
        return false;
    }
    has_complete_weights(dir)
}

/// Returns `true` when every relative path in `required_files` parses as a valid [`RepoPath`] and
/// exists as a non-empty file inside `dir`.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn is_complete_exact_files(dir: &Path, required_files: &[&str]) -> bool {
    let Ok(root) = CheckpointRoot::open(dir) else {
        return false;
    };
    required_files.iter().all(|rel| {
        RepoPath::parse(rel)
            .ok()
            .and_then(|rp| root.resolve_path(&rp).ok())
            .and_then(|p| fs::metadata(p).ok())
            .is_some_and(|m| m.is_file() && m.len() > 0)
    })
}

/// Locates a cached snapshot directory for `repo_id` at `revision` inside `cache_dir` satisfying
/// `predicate`.
///
/// Lookup order:
/// 1. Direct commit directory `snapshots/<revision>` (when `revision` is a valid snapshot SHA).
/// 2. Validated target in `refs/<revision>` (`FileName`, rejecting traversal).
/// 3. Most recently modified matching directory in `snapshots/*` (only when `revision == "main"`).
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn find_cached_snapshot<F>(
    cache_dir: &Path,
    repo_id: &str,
    revision: &str,
    predicate: F,
) -> Option<PathBuf>
where
    F: Fn(&Path) -> bool,
{
    find_cached_snapshot_with_legacy(cache_dir, repo_id, revision, &[], predicate)
}

/// Same as [`find_cached_snapshot`], additionally checking read-only legacy subdirectories under
/// `<cache_dir>/models--<org>--<repo>/` (e.g. `local` for legacy Cohere caches or `snapshots/main`
/// for legacy Unlimited-SVG caches) when `revision == "main"`.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn find_cached_snapshot_with_legacy<F>(
    cache_dir: &Path,
    repo_id: &str,
    revision: &str,
    legacy_rel_subdirs: &[&str],
    predicate: F,
) -> Option<PathBuf>
where
    F: Fn(&Path) -> bool,
{
    if validate_repo_id(repo_id).is_err() || validate_revision(revision).is_err() {
        return None;
    }
    let repo_dir = cache_dir.join(repo_cache_dirname(repo_id));
    let snapshots_dir = repo_dir.join("snapshots");

    if snapshots_dir.is_dir() {
        // 1. Direct commit SHA lookup (`snapshots/<revision>`), matching `huggingface_hub`.
        if validate_snapshot_sha(revision).is_ok() {
            let direct = snapshots_dir.join(revision);
            if direct.is_dir() && predicate(&direct) {
                return Some(direct);
            }
        }

        // 2. Exact commit referenced by `refs/<revision>`, validated as a plain FileName.
        if let Some(target) = read_validated_ref(&repo_dir, revision) {
            let candidate = target.join_to(&snapshots_dir);
            if candidate.is_dir() && predicate(&candidate) {
                return Some(candidate);
            }
        }

        // 3. Fallback scan of `snapshots/*` only for default `main`.
        if revision == "main" {
            let mut best: Option<(SystemTime, PathBuf)> = None;
            if let Ok(entries) = fs::read_dir(&snapshots_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() && predicate(&path) {
                        let mtime = entry
                            .metadata()
                            .and_then(|m| m.modified())
                            .unwrap_or(SystemTime::UNIX_EPOCH);
                        if best.as_ref().is_none_or(|(t, _)| mtime > *t) {
                            best = Some((mtime, path));
                        }
                    }
                }
            }
            if let Some((_, p)) = best {
                return Some(p);
            }
        }
    }

    // 4. Read-only compatibility lookup for legacy standalone cache paths (only for `main`).
    if revision == "main" {
        for rel in legacy_rel_subdirs {
            if let Ok(rp) = RepoPath::parse(rel) {
                let candidate = rp.join_to(&repo_dir);
                if candidate.is_dir() && predicate(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

/// Locates a cached `tokenizer.json` for `repo_id` at `revision` inside `cache_dir`.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn find_cached_tokenizer(cache_dir: &Path, repo_id: &str, revision: &str) -> Option<PathBuf> {
    let dir = find_cached_snapshot(cache_dir, repo_id, revision, |p| {
        p.join("tokenizer.json").is_file()
    })?;
    Some(dir.join("tokenizer.json"))
}

/// Computes the `.part` temporary staging path for atomic downloads.
#[must_use]
pub fn part_path_for(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

/// Recursively computes the size in bytes of a directory (bounded depth 6).
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn dir_size_bytes(dir: &Path) -> u64 {
    fn walk(path: &Path, depth: u8) -> u64 {
        if depth == 0 {
            return 0;
        }
        let mut total = 0_u64;
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Ok(meta) = fs::metadata(&p) {
                    if meta.is_file() {
                        total = total.saturating_add(meta.len());
                    } else if meta.is_dir() {
                        total = total.saturating_add(walk(&p, depth - 1));
                    }
                }
            }
        }
        total
    }
    walk(dir, 6)
}

/// Atomically writes `<repo_dir>/refs/<revision> = <sha>` using `.part` rename.
pub async fn commit_hf_ref(repo_dir: &Path, revision: &str, sha: &str) {
    if validate_revision(revision).is_err() || FileName::parse(sha).is_err() {
        tracing::warn!(revision, sha, "refusing to commit invalid HF ref target");
        return;
    }
    let ref_path = repo_dir.join("refs").join(revision);
    if let Some(parent) = ref_path.parent() {
        let _ = tokio::fs::create_dir_all(parent).await;
    }
    let ref_tmp = part_path_for(&ref_path);
    if let Err(err) = tokio::fs::write(&ref_tmp, sha).await {
        tracing::warn!(path = %ref_path.display(), error = %err, "failed writing HF ref tmp file");
    } else if let Err(err) = tokio::fs::rename(&ref_tmp, &ref_path).await {
        tracing::warn!(path = %ref_path.display(), error = %err, "failed committing HF ref file");
    }
}

/// Ensures `dest` (inside `snapshots/<sha>/<rel_path>`) links to `blobs/<blob_key>` using the
/// standard relative symlink layout of `huggingface_hub`.
///
/// # Errors
/// Returns [`crate::HubError::Io`] if parent creation or symlink creation fails.
pub async fn link_snapshot_to_blob(dest: &Path, rel_path: &RepoPath, blob_key: &str) -> Result<()> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    // Depth from `snapshots/<sha>/<sub...>/<file>` up to `repo_dir` is `2 + subdir_depth`.
    let subdir_depth = rel_path.subdir_depth();
    let mut rel_target = PathBuf::new();
    for _ in 0..subdir_depth.saturating_add(2) {
        rel_target.push("..");
    }
    rel_target.push("blobs");
    rel_target.push(blob_key);

    if tokio::fs::symlink_metadata(dest).await.is_ok() {
        if let Ok(existing) = tokio::fs::read_link(dest).await
            && existing == rel_target
        {
            return Ok(());
        }
        let _ = tokio::fs::remove_file(dest).await;
    }

    #[cfg(unix)]
    {
        tokio::fs::symlink(&rel_target, dest).await?;
    }
    #[cfg(not(unix))]
    {
        let blob_abs = dest.parent().unwrap_or(dest).join(&rel_target);
        tokio::fs::hard_link(&blob_abs, dest).await?;
    }
    Ok(())
}
