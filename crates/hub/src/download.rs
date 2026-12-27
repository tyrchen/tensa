//! Unified resumable Hugging Face Hub download engine (`clade:RFC-159`).
//!
//! Every remote filename is validated via [`tensa_core::RepoPath`] or [`tensa_core::FileName`] at
//! JSON deserialization time before any local path join or HTTP request is issued.
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::{Path, PathBuf},
    time::Duration,
};

use reqwest::{Client, header::AUTHORIZATION};
use secrecy::SecretString;
use serde::Deserialize;
use tensa_core::{FileName, RepoPath, ShardIndex};
use url::Url;

use crate::{
    cache::{
        commit_hf_ref, is_complete_exact_files, is_complete_model_snapshot, link_snapshot_to_blob,
    },
    transfer::{download_single_file, download_single_file_with_progress},
    validate::{
        DEFAULT_HF_ENDPOINT, HubError, Result, bearer_header, build_hf_api_url,
        build_hf_resolve_url, build_http_client, default_hf_cache_dir, repo_cache_dirname,
        resolve_hf_token, validate_blob_id, validate_endpoint, validate_repo_id, validate_revision,
        validate_snapshot_sha,
    },
};

/// Options controlling Hugging Face Hub resolution and downloading.
#[derive(Clone)]
pub struct HubOptions {
    /// Base HF Hub URL (defaults to `HF_ENDPOINT` env var or `https://huggingface.co`).
    pub endpoint: String,
    /// Optional HF access token (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / token file).
    pub token: Option<SecretString>,
    /// Git revision / branch / commit SHA (default: `"main"`).
    pub revision: String,
    /// Explicit cache root override (defaults to `HF_HUB_CACHE` / `HF_HOME/hub` /
    /// `~/.cache/huggingface/hub`).
    pub cache_dir: Option<PathBuf>,
    /// When `true`, fail instead of attempting network downloads when files are missing.
    pub offline: bool,
    /// When `true`, query Hugging Face Hub for the latest commit on `revision` even if a local
    /// snapshot already exists, reusing unchanged files from `blobs/` via symlinks.
    pub check_updates: bool,
    /// Whether to render interactive `indicatif` progress bars to stderr.
    pub show_progress: bool,
    /// Custom HTTP User-Agent string.
    pub user_agent: String,
}

impl fmt::Debug for HubOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HubOptions")
            .field("endpoint", &self.endpoint)
            .field("token", &self.token.as_ref().map(|_| "[REDACTED]"))
            .field("revision", &self.revision)
            .field("cache_dir", &self.cache_dir)
            .field("offline", &self.offline)
            .field("check_updates", &self.check_updates)
            .field("show_progress", &self.show_progress)
            .field("user_agent", &self.user_agent)
            .finish()
    }
}

impl HubOptions {
    /// Builds [`HubOptions`] from environment variables (`HF_ENDPOINT`, `HF_TOKEN`,
    /// `HUGGING_FACE_HUB_TOKEN`, `HF_HUB_CACHE`, `HF_HOME`) and token files.
    #[must_use]
    pub fn from_env(endpoint_override: Option<String>, offline: bool) -> Self {
        let endpoint = endpoint_override
            .or_else(|| std::env::var("HF_ENDPOINT").ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
        Self {
            endpoint,
            token: resolve_hf_token(),
            revision: "main".to_owned(),
            cache_dir: None,
            offline,
            check_updates: false,
            show_progress: true,
            user_agent: format!("tensa/{}", env!("CARGO_PKG_VERSION")),
        }
    }

    /// Resolves the effective Hugging Face Hub cache root directory.
    #[must_use]
    pub fn resolved_cache_dir(&self) -> PathBuf {
        self.cache_dir.clone().unwrap_or_else(default_hf_cache_dir)
    }
}

/// Filter selecting which files from a Hugging Face model repository to download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadFilter<'a> {
    /// Full model weights + standard config/tokenizer metadata.
    FullModel,
    /// Lightweight companion tokenizer files only.
    TokenizerOnly,
    /// Exact set of relative repository paths.
    ExactFiles(&'a [&'a str]),
    /// Causal LM training checkpoint files (safetensors + index + tokenizer/config metadata).
    CausalLm,
}

impl DownloadFilter<'_> {
    /// Returns `true` when `path` matches this download filter.
    #[must_use]
    pub fn matches(self, path: &RepoPath) -> bool {
        let name = path.as_str();
        match self {
            Self::TokenizerOnly => {
                matches!(
                    name,
                    "tokenizer.json" | "tokenizer_config.json" | "chat_template.jinja"
                )
            }
            Self::ExactFiles(files) => files.contains(&name),
            Self::FullModel => {
                let basename = path.file_name();
                name.ends_with(".safetensors")
                    || matches!(
                        basename,
                        "config.json"
                            | "decision_config.json"
                            | "model.safetensors.index.json"
                            | "tokenizer.json"
                            | "tokenizer_config.json"
                            | "special_tokens_map.json"
                            | "processor_config.json"
                            | "chat_template.jinja"
                            | "generation_config.json"
                    )
            }
            Self::CausalLm => {
                let lower = name.to_ascii_lowercase();
                matches!(
                    lower.as_str(),
                    "config.json"
                        | "tokenizer.json"
                        | "tokenizer_config.json"
                        | "generation_config.json"
                        | "special_tokens_map.json"
                        | "chat_template.jinja"
                        | "vocab.json"
                        | "merges.txt"
                ) || lower.ends_with(".safetensors")
                    || lower.ends_with(".safetensors.index.json")
            }
        }
    }
}

/// Parsed Hugging Face `/api/models/<repo>/revision/<rev>?blobs=true` response.
///
/// Every sibling's `rfilename` is validated as a [`RepoPath`] during JSON deserialization so
/// malformed or traversal paths fail the entire operation immediately.
#[derive(Debug, Clone, Deserialize)]
pub struct HfRepoInfo {
    /// Resolved commit SHA.
    pub sha: String,
    /// All files in the repository tree, each validated as a [`RepoPath`].
    #[serde(default)]
    pub siblings: Vec<HfSibling>,
}

/// Optional Git LFS metadata attached to a [`HfSibling`].
#[derive(Debug, Clone, Deserialize)]
pub struct HfLfsInfo {
    /// SHA-256 hex digest of the LFS object.
    pub sha256: String,
    /// Expected byte length of the LFS object.
    #[serde(default)]
    pub size: Option<u64>,
}

/// One file entry returned in [`HfRepoInfo::siblings`].
#[derive(Debug, Clone, Deserialize)]
pub struct HfSibling {
    /// Validated relative path inside the repository.
    pub rfilename: RepoPath,
    /// Optional Git blob SHA-1.
    #[serde(rename = "blobId", default)]
    pub blob_id: Option<String>,
    /// Optional byte length.
    #[serde(default)]
    pub size: Option<u64>,
    /// Optional Git LFS digest and size.
    #[serde(default)]
    pub lfs: Option<HfLfsInfo>,
}

impl HfSibling {
    /// Returns the content-addressed blob identifier (`lfs.sha256` or git `blobId`) and optional
    /// expected size, matching `huggingface_hub`'s `blobs/` cache layout.
    #[must_use]
    pub fn blob_key_and_size(&self) -> Option<(&str, Option<u64>)> {
        if let Some(ref lfs) = self.lfs
            && validate_blob_id(&lfs.sha256).is_ok()
        {
            return Some((lfs.sha256.as_str(), lfs.size.or(self.size)));
        }
        if let Some(ref bid) = self.blob_id
            && validate_blob_id(bid).is_ok()
        {
            return Some((bid.as_str(), self.size));
        }
        None
    }
}

/// Outcome returned by [`download_repo_files`].
#[derive(Debug, Clone)]
pub struct DownloadedRepo {
    /// Local snapshot directory (`<cache>/models--<org>--<repo>/snapshots/<sha>`).
    pub snapshot_dir: PathBuf,
    /// `true` when zero files had to be fetched over the network.
    pub was_already_latest: bool,
    /// Number of files reused from local `blobs/` or snapshot cache.
    pub reused_files: usize,
    /// Total bytes reused from cache.
    pub reused_bytes: u64,
    /// Number of files downloaded over the network.
    pub downloaded_files: usize,
}

/// Outcome returned by [`download_sharded_model_files`].
#[derive(Debug, Clone)]
pub struct DownloadedShardedModel {
    /// Local snapshot directory containing all downloaded files.
    pub model_dir: PathBuf,
    /// Resolved local paths to all `.safetensors` shard files (single or sharded).
    pub weight_files: Vec<PathBuf>,
}

#[allow(clippy::disallowed_methods)]
fn is_snapshot_complete_for_filter(dir: &Path, filter: DownloadFilter<'_>) -> bool {
    match filter {
        DownloadFilter::FullModel | DownloadFilter::CausalLm => is_complete_model_snapshot(dir),
        DownloadFilter::TokenizerOnly => dir.join("tokenizer.json").is_file(),
        DownloadFilter::ExactFiles(files) => is_complete_exact_files(dir, files),
    }
}

/// Queries the Hugging Face Hub API for `repo_id` at `opts.revision`, validates every remote path
/// in `siblings` as a [`RepoPath`], reuses matching `blobs/`, and downloads missing files into
/// `<cache_dir>/models--<org>--<repo>/snapshots/<sha>/`.
///
/// # Errors
/// Returns [`HubError`] on validation failure, offline mode, HTTP/network failure, or I/O error.
#[allow(clippy::disallowed_methods)]
pub async fn download_repo_files(
    repo_id: &str,
    cache_dir: &Path,
    opts: &HubOptions,
    filter: DownloadFilter<'_>,
) -> Result<DownloadedRepo> {
    validate_repo_id(repo_id)?;
    validate_revision(&opts.revision)?;
    let base_url = validate_endpoint(&opts.endpoint)?;
    if opts.offline {
        return Err(HubError::Offline(format!(
            "model `{repo_id}` is not cached under {} and offline mode is active",
            cache_dir.display()
        )));
    }

    let client = build_http_client(
        &opts.user_agent,
        Duration::from_secs(30),
        Duration::from_secs(180),
    )?;
    let api_url = build_hf_api_url(&base_url, repo_id, &opts.revision)?;
    let mut meta_req = client.get(api_url.clone());
    if let Some(ref tok) = opts.token {
        meta_req = meta_req.header(AUTHORIZATION, bearer_header(tok)?);
    }
    let meta_resp = meta_req.send().await.map_err(|source| HubError::Network {
        context: format!("failed to query Hugging Face metadata at {api_url}"),
        source,
    })?;
    if !meta_resp.status().is_success() {
        return Err(HubError::HttpStatus {
            status: meta_resp.status().as_u16(),
            context: format!(
                "`{repo_id}` (rev `{}`). Set HF_TOKEN if gated, or HF_ENDPOINT for a mirror",
                opts.revision
            ),
        });
    }
    let body = meta_resp
        .bytes()
        .await
        .map_err(|source| HubError::Network {
            context: format!("failed reading metadata response for `{repo_id}`"),
            source,
        })?;
    let info: HfRepoInfo = serde_json::from_slice(&body).map_err(|source| HubError::Json {
        context: format!("repository file list for `{repo_id}`"),
        source,
    })?;
    validate_snapshot_sha(&info.sha)?;

    let files: Vec<HfSibling> = info
        .siblings
        .into_iter()
        .filter(|s| filter.matches(&s.rfilename))
        .collect();
    if files.is_empty() {
        return Err(HubError::Download(format!(
            "no matching files found in `{repo_id}` for download filter {filter:?}"
        )));
    }

    let repo_dir = cache_dir.join(repo_cache_dirname(repo_id));
    let snapshot_dir = repo_dir.join("snapshots").join(&info.sha);
    let blobs_dir = repo_dir.join("blobs");

    // Fast path when remote revision SHA is already complete locally.
    if is_snapshot_complete_for_filter(&snapshot_dir, filter)
        && files
            .iter()
            .all(|f| f.rfilename.join_to(&snapshot_dir).is_file())
    {
        commit_hf_ref(&repo_dir, &opts.revision, &info.sha).await;
        return Ok(DownloadedRepo {
            snapshot_dir,
            was_already_latest: true,
            reused_files: files.len(),
            reused_bytes: 0,
            downloaded_files: 0,
        });
    }

    tokio::fs::create_dir_all(&snapshot_dir).await?;

    let mut reused_files = 0_usize;
    let mut reused_bytes = 0_u64;
    let mut to_download: Vec<&HfSibling> = Vec::new();

    for sib in &files {
        let dest = sib.rfilename.join_to(&snapshot_dir);
        if let Some((blob_key, expected_size)) = sib.blob_key_and_size() {
            let blob_path = blobs_dir.join(blob_key);
            if let Ok(meta) = tokio::fs::metadata(&blob_path).await
                && meta.is_file()
                && meta.len() > 0
                && expected_size.is_none_or(|sz| meta.len() == sz)
            {
                link_snapshot_to_blob(&dest, &sib.rfilename, blob_key).await?;
                reused_files += 1;
                reused_bytes = reused_bytes.saturating_add(meta.len());
                continue;
            }
        } else if tokio::fs::metadata(&dest)
            .await
            .is_ok_and(|m| m.is_file() && m.len() > 0)
        {
            reused_files += 1;
            continue;
        }
        to_download.push(sib);
    }

    let download_count = to_download.len();
    for (idx, sib) in to_download.iter().enumerate() {
        let rel_path = &sib.rfilename;
        let dest = rel_path.join_to(&snapshot_dir);
        let file_url = build_hf_resolve_url(&base_url, repo_id, &info.sha, rel_path)?;

        if let Some((blob_key, _expected_size)) = sib.blob_key_and_size() {
            tokio::fs::create_dir_all(&blobs_dir).await?;
            let blob_path = blobs_dir.join(blob_key);
            download_single_file(
                &client,
                &file_url,
                &blob_path,
                opts.token.as_ref(),
                opts.show_progress,
                idx + 1,
                download_count,
                rel_path.as_str(),
            )
            .await?;
            link_snapshot_to_blob(&dest, rel_path, blob_key).await?;
        } else {
            if let Some(parent) = dest.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            download_single_file(
                &client,
                &file_url,
                &dest,
                opts.token.as_ref(),
                opts.show_progress,
                idx + 1,
                download_count,
                rel_path.as_str(),
            )
            .await?;
        }
    }

    commit_hf_ref(&repo_dir, &opts.revision, &info.sha).await;

    Ok(DownloadedRepo {
        snapshot_dir,
        was_already_latest: download_count == 0,
        reused_files,
        reused_bytes,
        downloaded_files: download_count,
    })
}

/// Downloads `base_files` plus either single-file `model.safetensors` or sharded
/// `model.safetensors.index.json` + all shards into the standard Hugging Face cache layout
/// (`<cache>/models--<org>--<repo>/snapshots/<sha_or_rev>/`).
///
/// Security guarantee (`clade:RFC-159`): when falling back to `model.safetensors.index.json`, the
/// entire index is parsed into [`ShardIndex`] (validating every shard as a [`FileName`] and
/// rejecting empty `weight_map`) **before** issuing any shard HTTP request or touching disk.
///
/// # Errors
/// Returns [`HubError`] on invalid repo/path names, offline mode, HTTP/network failure, invalid
/// index JSON, or filesystem error.
#[allow(clippy::disallowed_methods)]
pub async fn download_sharded_model_files(
    repo_id: &str,
    base_files: &[&str],
    opts: &HubOptions,
) -> Result<DownloadedShardedModel> {
    validate_repo_id(repo_id)?;
    validate_revision(&opts.revision)?;
    let base_url = validate_endpoint(&opts.endpoint)?;
    if opts.offline {
        return Err(HubError::Offline(format!(
            "model `{repo_id}` is not cached and offline mode is active"
        )));
    }

    let validated_base: Vec<RepoPath> = base_files
        .iter()
        .map(|raw| {
            RepoPath::parse(raw).map_err(|source| HubError::InvalidPathName {
                context: "required model file list",
                source,
            })
        })
        .collect::<Result<_>>()?;

    let client = build_http_client(
        &opts.user_agent,
        Duration::from_secs(30),
        Duration::from_secs(600),
    )?;

    // Resolve commit SHA via HF API when available; fall back cleanly to validated revision name
    // (e.g. `"main"`) for lightweight mirrors or loopback test servers that only serve `/resolve/`.
    let resolved_rev = resolve_snapshot_rev_or_fallback(&client, &base_url, repo_id, opts).await?;

    let cache_dir = opts.resolved_cache_dir();
    let repo_dir = cache_dir.join(repo_cache_dirname(repo_id));
    let snapshot_dir = repo_dir.join("snapshots").join(resolved_rev.as_str());
    tokio::fs::create_dir_all(&snapshot_dir).await?;

    let base_count = validated_base.len();
    for (idx, rel_path) in validated_base.iter().enumerate() {
        let dest = rel_path.join_to(&snapshot_dir);
        if !tokio::fs::metadata(&dest)
            .await
            .is_ok_and(|m| m.is_file() && m.len() > 0)
        {
            if let Some(parent) = dest.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            let url = build_hf_resolve_url(&base_url, repo_id, resolved_rev.as_str(), rel_path)?;
            download_single_file(
                &client,
                &url,
                &dest,
                opts.token.as_ref(),
                opts.show_progress,
                idx + 1,
                base_count,
                rel_path.as_str(),
            )
            .await?;
        }
    }

    let single_name = FileName::parse(ShardIndex::SINGLE_FILE_NAME).map_err(|source| {
        HubError::InvalidPathName {
            context: ShardIndex::SINGLE_FILE_NAME,
            source,
        }
    })?;
    let single_dest = single_name.join_to(&snapshot_dir);
    let weight_files = if tokio::fs::metadata(&single_dest)
        .await
        .is_ok_and(|m| m.is_file() && m.len() > 0)
    {
        vec![single_dest]
    } else {
        let single_repo_path: RepoPath = single_name.clone().into();
        let single_url =
            build_hf_resolve_url(&base_url, repo_id, resolved_rev.as_str(), &single_repo_path)?;
        let try_single = download_single_file(
            &client,
            &single_url,
            &single_dest,
            opts.token.as_ref(),
            opts.show_progress,
            1,
            1,
            single_name.as_str(),
        )
        .await;

        if try_single.is_ok() {
            vec![single_dest]
        } else {
            let idx_name = FileName::parse(ShardIndex::INDEX_FILE_NAME).map_err(|source| {
                HubError::InvalidPathName {
                    context: ShardIndex::INDEX_FILE_NAME,
                    source,
                }
            })?;
            let idx_dest = idx_name.join_to(&snapshot_dir);
            let idx_repo_path: RepoPath = idx_name.clone().into();
            let idx_url =
                build_hf_resolve_url(&base_url, repo_id, resolved_rev.as_str(), &idx_repo_path)?;
            download_single_file(
                &client,
                &idx_url,
                &idx_dest,
                opts.token.as_ref(),
                opts.show_progress,
                1,
                1,
                idx_name.as_str(),
            )
            .await?;

            // Validate ALL shard filenames before downloading any shard.
            let parsed = ShardIndex::load_from_path(&idx_dest)?;
            let shards = parsed.into_unique_shards();
            let shard_total = shards.len();
            let mut paths = Vec::with_capacity(shard_total);
            for (idx, shard) in shards.into_iter().enumerate() {
                let sdest = shard.join_to(&snapshot_dir);
                if !tokio::fs::metadata(&sdest)
                    .await
                    .is_ok_and(|m| m.is_file() && m.len() > 0)
                {
                    let shard_repo_path: RepoPath = shard.clone().into();
                    let shard_url = build_hf_resolve_url(
                        &base_url,
                        repo_id,
                        resolved_rev.as_str(),
                        &shard_repo_path,
                    )?;
                    download_single_file(
                        &client,
                        &shard_url,
                        &sdest,
                        opts.token.as_ref(),
                        opts.show_progress,
                        idx + 1,
                        shard_total,
                        shard.as_str(),
                    )
                    .await?;
                }
                paths.push(sdest);
            }
            paths
        }
    };

    commit_hf_ref(&repo_dir, &opts.revision, resolved_rev.as_str()).await;

    Ok(DownloadedShardedModel {
        model_dir: snapshot_dir,
        weight_files,
    })
}

/// Synchronous wrapper around [`download_sharded_model_files`] safe to call from both plain OS
/// threads (such as dedicated Metal worker threads) and inside an existing Tokio runtime.
///
/// # Errors
/// Propagates any [`HubError`] from [`download_sharded_model_files`].
pub fn download_sharded_model_files_blocking(
    repo_id: &str,
    base_files: &[&str],
    opts: &HubOptions,
) -> Result<DownloadedShardedModel> {
    let run = || -> Result<DownloadedShardedModel> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(download_sharded_model_files(repo_id, base_files, opts))
    };

    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| {
            s.spawn(run)
                .join()
                .map_err(|_| HubError::Download("blocking hub worker thread panicked".to_owned()))?
        })
    } else {
        run()
    }
}

/// Downloads a fixed set of validated [`RepoPath`]s from `repo_id` directly into `target_dir`
/// with resumable `.part` staging and an optional `(file_id, downloaded_bytes, total_bytes)`
/// progress callback.
///
/// # Errors
/// Returns [`HubError`] on validation failure, offline mode, HTTP/network failure, or I/O error.
#[allow(clippy::disallowed_methods)]
pub async fn download_exact_files_to_dir<F>(
    repo_id: &str,
    files: &[(&str, RepoPath, u64)],
    target_dir: &Path,
    opts: &HubOptions,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(&str, u64, u64),
{
    validate_repo_id(repo_id)?;
    validate_revision(&opts.revision)?;
    let base_url = validate_endpoint(&opts.endpoint)?;
    if opts.offline {
        return Err(HubError::Offline(format!(
            "model `{repo_id}` is not cached under {} and offline mode is active",
            target_dir.display()
        )));
    }
    tokio::fs::create_dir_all(target_dir).await?;

    let client = build_http_client(
        &opts.user_agent,
        Duration::from_secs(30),
        Duration::from_secs(600),
    )?;

    for (idx, (id, rel_path, expected_bytes)) in files.iter().enumerate() {
        let dest = rel_path.join_to(target_dir);
        if let Ok(meta) = tokio::fs::metadata(&dest).await
            && meta.is_file()
            && meta.len() > 0
            && (*expected_bytes == 0 || meta.len() >= *expected_bytes)
        {
            on_progress(id, meta.len(), (*expected_bytes).max(meta.len()));
            continue;
        }
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let url = build_hf_resolve_url(&base_url, repo_id, &opts.revision, rel_path)?;
        download_single_file_with_progress(
            &client,
            &url,
            &dest,
            opts.token.as_ref(),
            opts.show_progress,
            idx + 1,
            files.len(),
            rel_path.as_str(),
            |written, total| {
                let effective_total = if total > 0 { total } else { *expected_bytes };
                on_progress(id, written, effective_total);
            },
        )
        .await?;
    }
    Ok(())
}

async fn resolve_snapshot_rev_or_fallback(
    client: &Client,
    base_url: &Url,
    repo_id: &str,
    opts: &HubOptions,
) -> Result<FileName> {
    if let Ok(api_url) = build_hf_api_url(base_url, repo_id, &opts.revision) {
        let mut req = client.get(api_url);
        if let Some(ref tok) = opts.token {
            req = req.header(AUTHORIZATION, bearer_header(tok)?);
        }
        if let Ok(resp) = req.send().await
            && resp.status().is_success()
            && let Ok(bytes) = resp.bytes().await
            && let Ok(info) = serde_json::from_slice::<HfRepoShaOnly>(&bytes)
            && validate_snapshot_sha(&info.sha).is_ok()
            && let Ok(fname) = FileName::parse(&info.sha)
        {
            return Ok(fname);
        }
    }
    let fallback = opts.revision.replace('/', "--");
    FileName::parse(&fallback).map_err(|source| HubError::InvalidPathName {
        context: "snapshot revision",
        source,
    })
}

#[derive(Debug, Deserialize)]
struct HfRepoShaOnly {
    sha: String,
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use axum::{Router, extract::Path as AxumPath, http::StatusCode, routing::get};
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn test_should_reject_traversal_shard_index_without_writing_or_fetching_shard() {
        let shard_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&shard_hits);

        let app = Router::new()
            .route(
                "/evil/repo/resolve/{rev}/config.json",
                get(|| async { r#"{"ok":true}"# }),
            )
            .route(
                "/evil/repo/resolve/{rev}/model.safetensors",
                get(|| async { (StatusCode::NOT_FOUND, "sharded") }),
            )
            .route(
                "/evil/repo/resolve/{rev}/model.safetensors.index.json",
                get(|| async { r#"{"weight_map":{"w":"../escape.safetensors"}}"# }),
            )
            .route(
                "/evil/repo/resolve/{rev}/{*rest}",
                get(move |AxumPath((_rev, _rest)): AxumPath<(String, String)>| {
                    let hits = Arc::clone(&hits_clone);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        "PAYLOAD"
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = tempfile::tempdir().unwrap();
        let escape_target = tmp.path().join("escape.safetensors");
        tokio::fs::write(&escape_target, b"ORIGINAL").await.unwrap();
        let cache_root = tmp.path().join("cache");

        let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
        opts.cache_dir = Some(cache_root.clone());
        opts.show_progress = false;

        let err = download_sharded_model_files("evil/repo", &["config.json"], &opts)
            .await
            .expect_err("traversal shard index must be rejected");
        assert!(
            err.to_string().contains("must be a plain file name"),
            "unexpected error: {err}"
        );
        assert_eq!(
            shard_hits.load(Ordering::SeqCst),
            0,
            "must not issue any shard HTTP request on invalid index"
        );
        assert_eq!(
            tokio::fs::read(&escape_target).await.unwrap(),
            b"ORIGINAL",
            "pre-existing file outside cache must remain untouched"
        );
        assert!(
            !cache_root
                .join("models--evil--repo")
                .join("snapshots")
                .join("escape.safetensors")
                .exists(),
            "must not create files outside snapshot dir"
        );

        server.abort();
    }

    #[tokio::test]
    async fn test_should_reject_traversal_sibling_in_repo_file_list() {
        let app = Router::new().route(
            "/api/models/evil/repo/revision/main",
            get(|| async {
                r#"{"sha":"0123456789abcdef0123456789abcdef01234567","siblings":[{"rfilename":"config.json"},{"rfilename":"../pwned.safetensors"}]}"#
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = tempfile::tempdir().unwrap();
        let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
        opts.cache_dir = Some(tmp.path().to_path_buf());
        opts.show_progress = false;

        let err = download_repo_files("evil/repo", tmp.path(), &opts, DownloadFilter::FullModel)
            .await
            .expect_err("malicious sibling path must fail deserialization");
        assert!(
            err.to_string().contains("repository file list"),
            "unexpected error: {err}"
        );

        server.abort();
    }
}
