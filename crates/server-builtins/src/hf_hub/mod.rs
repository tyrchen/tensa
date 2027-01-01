//! Zero-Python Hugging Face Hub dataset pull (`hf:org/repo[:subset][:split]`) and artifact/dataset
//! push (`tensa push` / `--push-to-hub`) over pure Rust `reqwest`.
//!
//! - **Dataset Pull**: queries `GET /api/datasets/{repo}/parquet` (falling back to
//!   `/api/datasets/{repo}/tree/main` for raw `.parquet`/`.jsonl`/`.csv` repos), downloads shards
//!   atomically into `~/.cache/huggingface/tensa-datasets/...`, and returns the cached directory
//!   directly to `tensa-lm-train`'s native Parquet / JSONL loaders.
//! - **Hub Push**: creates the target model or dataset repository if missing, classifies files via
//!   `/preupload/main`, uploads binary/large files (`.safetensors`, `.parquet`) through Git-LFS
//!   batch + presigned PUT, and commits everything atomically via `/commit/main` NDJSON.
#![forbid(unsafe_code)]

mod push;
#[cfg(test)]
mod tests;

use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::{
    Client,
    header::{AUTHORIZATION, HeaderValue},
};
use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use tensa_core::{FileName, RepoPath};
use tensa_hub::{DownloadFilter, HubOptions};
use tokio::io::AsyncWriteExt;
use url::Url;

pub use self::push::{
    PushHubOptions, PushHubReport, push_to_hf_hub, push_to_hf_hub_blocking, require_hf_token,
};

/// Default Hugging Face Hub base endpoint.
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

static CLIENT_VERSION: OnceLock<&'static str> = OnceLock::new();

/// Sets the product/client version reported in Hugging Face Hub `User-Agent` headers and commit
/// descriptions. Call once at binary startup (e.g. `tensa-cli`); subsequent calls are ignored.
pub fn set_client_version(version: &'static str) {
    let _ = CLIENT_VERSION.set(version);
}

/// Returns the configured product/client version, falling back to this crate's version.
pub(crate) fn client_version() -> &'static str {
    CLIENT_VERSION
        .get()
        .copied()
        .unwrap_or(env!("CARGO_PKG_VERSION"))
}

const MAX_SHARDS_DEFAULT: usize = 64;
const DATASET_COMPLETE_MARKER: &str = ".tensa_dataset_complete.json";

/// Parsed `hf:<owner>/<repo>[:<subset>][:<split>]` dataset URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfDatasetSpec {
    /// Hugging Face dataset repository ID (`owner/name`).
    pub repo_id: String,
    /// Optional dataset config/subset name (e.g. `"default"`, `"main"`).
    pub subset: Option<String>,
    /// Target split name (`"train"`, `"test"`, `"validation"`, ...).
    pub split: String,
    /// Whether the split was explicitly requested by the user.
    pub explicit_split: bool,
}

impl HfDatasetSpec {
    /// Parses a dataset input string. Returns `Ok(None)` if `raw` does not start with `"hf:"`.
    ///
    /// Supported forms:
    /// - `hf:org/repo` (defaults to split `train`)
    /// - `hf:org/repo:split`
    /// - `hf:org/repo:subset:split`
    ///
    /// # Errors
    ///
    /// Returns an error if the `hf:` URI is malformed or contains invalid characters / path
    /// traversal segments.
    pub fn parse(raw: &str) -> Result<Option<Self>> {
        let trimmed = raw.trim();
        let Some(rest) = trimmed.strip_prefix("hf:") else {
            return Ok(None);
        };
        let parts: Vec<&str> = rest.split(':').collect();
        let (repo_id, subset, split, explicit_split) = match parts.as_slice() {
            [repo] => (*repo, None, "train".to_owned(), false),
            [repo, split] => (*repo, None, (*split).to_owned(), true),
            [repo, subset, split] => (*repo, Some((*subset).to_owned()), (*split).to_owned(), true),
            _ => bail!(
                "invalid HuggingFace dataset URI `{raw}`: expected `hf:owner/repo`, \
                 `hf:owner/repo:split`, or `hf:owner/repo:subset:split`"
            ),
        };
        validate_hf_repo_id(repo_id)?;
        if let Some(ref sub) = subset {
            validate_hf_segment("subset", sub)?;
        }
        validate_hf_segment("split", &split)?;

        Ok(Some(Self {
            repo_id: repo_id.to_owned(),
            subset,
            split,
            explicit_split,
        }))
    }
}

/// Validates a Hugging Face `owner/name` repository identifier against allowlist & traversal rules.
pub fn validate_hf_repo_id(repo_id: &str) -> Result<(&str, &str)> {
    let mut parts = repo_id.split('/');
    let Some(owner) = parts.next() else {
        bail!("invalid HuggingFace repo_id `{repo_id}`: expected `owner/name`");
    };
    let Some(name) = parts.next() else {
        bail!("invalid HuggingFace repo_id `{repo_id}`: expected `owner/name`");
    };
    if parts.next().is_some() {
        bail!("invalid HuggingFace repo_id `{repo_id}`: too many `/` separators");
    }
    validate_hf_segment("owner", owner)?;
    validate_hf_segment("repo name", name)?;
    Ok((owner, name))
}

fn validate_hf_segment(label: &str, seg: &str) -> Result<()> {
    if seg.is_empty() || seg.len() > 96 {
        bail!("invalid HuggingFace {label} `{seg}`: length must be 1..=96 bytes");
    }
    if seg == "." || seg == ".." || seg.contains("..") {
        bail!("invalid HuggingFace {label} `{seg}`: path traversal segment not allowed");
    }
    if !seg
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        bail!(
            "invalid HuggingFace {label} `{seg}`: only ASCII letters, digits, `-`, `_`, `.` \
             allowed"
        );
    }
    Ok(())
}

/// Options controlling Hugging Face dataset download & caching.
#[derive(Debug, Clone)]
pub struct HfDatasetPullOptions {
    /// Hugging Face Hub endpoint (defaults to `HF_ENDPOINT` or `https://huggingface.co`).
    pub endpoint: String,
    /// Optional Bearer token from `HF_TOKEN`.
    pub token: Option<SecretString>,
    /// Local datasets cache root directory.
    pub cache_root: PathBuf,
    /// Disallow network calls; fail if not already cached locally.
    pub offline: bool,
    /// Maximum number of Parquet/JSONL shards to pull per split.
    pub max_shards: usize,
}

impl HfDatasetPullOptions {
    /// Builds pull options from standard Hugging Face environment variables.
    #[must_use]
    pub fn from_env() -> Self {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
        let token = std::env::var("HF_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(SecretString::from);
        let offline = std::env::var("HF_HUB_OFFLINE")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        Self {
            endpoint,
            token,
            cache_root: default_hf_datasets_cache_root(),
            offline,
            max_shards: MAX_SHARDS_DEFAULT,
        }
    }
}

/// Default cache root for Hugging Face datasets pulled by `tensa`
/// (`~/.cache/huggingface/tensa-datasets`).
#[must_use]
pub fn default_hf_datasets_cache_root() -> PathBuf {
    if let Ok(dir) = std::env::var("HF_DATASETS_CACHE")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir).join("tensa-datasets");
    }
    if let Ok(home) = std::env::var("HF_HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join("tensa-datasets");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("tensa-datasets");
    }
    std::env::temp_dir().join("tensa-datasets")
}

#[derive(Debug, Serialize, Deserialize)]
struct DatasetCompleteMarker {
    repo_id: String,
    subset: String,
    split: String,
    files: Vec<FileName>,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type", default)]
    entry_type: String,
    path: RepoPath,
}

/// Default Hugging Face model hub cache root (`~/.cache/huggingface/hub`).
#[must_use]
pub fn default_hf_models_cache_root() -> PathBuf {
    tensa_hub::default_hf_cache_dir()
}

/// Downloads a Hugging Face Causal LM checkpoint into standard
/// `~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/<sha>/` layout (zero Python) when
/// not already cached locally (`clade:RFC-159`).
///
/// # Errors
///
/// Returns an error if `repo_id` is invalid, any remote sibling path fails [`RepoPath`]
/// validation, offline mode is active without a cached snapshot, or any required file fails to
/// download.
#[allow(clippy::disallowed_methods)]
pub async fn download_hf_model_snapshot(
    repo_id: &str,
    hub_cache_root: &Path,
    opts: &HfDatasetPullOptions,
) -> Result<PathBuf> {
    validate_hf_repo_id(repo_id)?;

    // Fast path: reuse any complete existing snapshot on disk.
    if let Some(found) = tensa_hub::find_cached_snapshot(hub_cache_root, repo_id, "main", |p| {
        p.join("config.json").is_file() && p.join("tokenizer.json").is_file()
    }) {
        return Ok(found);
    }

    let mut hub_opts = HubOptions::from_env(Some(opts.endpoint.clone()), opts.offline);
    hub_opts.token = opts.token.clone();
    hub_opts.cache_dir = Some(hub_cache_root.to_path_buf());
    hub_opts.show_progress = false;

    let downloaded = tensa_hub::download_repo_files(
        repo_id,
        hub_cache_root,
        &hub_opts,
        DownloadFilter::CausalLm,
    )
    .await
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(downloaded.snapshot_dir)
}

fn build_http_client() -> Result<Client> {
    tensa_hub::build_http_client(
        &format!("tensa/{}", client_version()),
        Duration::from_secs(30),
        Duration::from_secs(180),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

fn bearer_header(token: &SecretString) -> Result<HeaderValue> {
    tensa_hub::bearer_header(token).map_err(|e| anyhow::anyhow!("{e}"))
}

fn parse_endpoint_url(endpoint: &str) -> Result<Url> {
    tensa_hub::validate_endpoint(endpoint).map_err(|e| anyhow::anyhow!("{e}"))
}

/// Resolves a `--data` argument that may be either a local path or a `hf:org/repo[:subset][:split]`
/// URI. Downloads and caches Parquet/JSONL shards automatically when `hf:` is used.
pub fn resolve_dataset_input(raw: &str) -> Result<PathBuf> {
    let Some(spec) = HfDatasetSpec::parse(raw)? else {
        return Ok(PathBuf::from(raw));
    };
    let opts = HfDatasetPullOptions::from_env();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to initialize async runtime for HuggingFace dataset download")?;
    let (local_dir, from_cache) = rt.block_on(resolve_or_download_hf_dataset(&spec, &opts))?;
    let mut err = io::stderr().lock();
    let _ = writeln!(
        err,
        "{} HF dataset `{}` (split={}) -> {}",
        if from_cache {
            "Using cached"
        } else {
            "Downloaded"
        },
        spec.repo_id,
        spec.split,
        local_dir.display()
    );
    Ok(local_dir)
}

/// Downloads (or reuses cached) shards for `spec` from Hugging Face Hub without Python.
///
/// Returns `(local_directory, from_cache)`.
#[allow(clippy::disallowed_methods)]
pub async fn resolve_or_download_hf_dataset(
    spec: &HfDatasetSpec,
    opts: &HfDatasetPullOptions,
) -> Result<(PathBuf, bool)> {
    let base_url = parse_endpoint_url(&opts.endpoint)?;
    let repo_slug = spec.repo_id.replace('/', "--");
    let subset_dir_name = spec.subset.as_deref().unwrap_or("default");
    let target_dir = opts
        .cache_root
        .join(&repo_slug)
        .join(subset_dir_name)
        .join(&spec.split);

    // Check local complete cache first.
    let marker_path = target_dir.join(DATASET_COMPLETE_MARKER);
    if marker_path.is_file()
        && let Ok(raw) = fs::read_to_string(&marker_path)
        && let Ok(marker) = serde_json::from_str::<DatasetCompleteMarker>(&raw)
        && !marker.files.is_empty()
        && marker
            .files
            .iter()
            .all(|f| fs::metadata(f.join_to(&target_dir)).is_ok_and(|m| m.is_file() && m.len() > 0))
    {
        return Ok((target_dir, true));
    }

    if opts.offline {
        bail!(
            "HuggingFace dataset `hf:{}` (split `{}`) is not cached at `{}` and offline mode is \
             active",
            spec.repo_id,
            spec.split,
            target_dir.display()
        );
    }

    let client = build_http_client()?;
    let base_str = base_url.as_str().trim_end_matches('/');

    // 1. Primary discovery: HuggingFace auto-converted Parquet index API.
    let pq_api = format!("{base_str}/api/datasets/{}/parquet", spec.repo_id);
    let mut req = client.get(&pq_api);
    if let Some(ref tok) = opts.token {
        req = req.header(AUTHORIZATION, bearer_header(tok)?);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to query HuggingFace parquet API `{pq_api}`"))?;

    let mut download_urls: Vec<(String, String)> = Vec::new();
    let mut resolved_subset = subset_dir_name.to_owned();
    let mut resolved_split = spec.split.clone();

    if resp.status().is_success() {
        let tree: BTreeMap<String, BTreeMap<String, Vec<String>>> = resp
            .json()
            .await
            .context("failed to parse HuggingFace /parquet JSON response")?;

        if !tree.is_empty() {
            let subset_key = if let Some(ref wanted) = spec.subset {
                if tree.contains_key(wanted) {
                    wanted.clone()
                } else {
                    let avail: Vec<&str> = tree.keys().map(String::as_str).collect();
                    bail!(
                        "dataset `{}` has no subset `{wanted}` (available: {})",
                        spec.repo_id,
                        avail.join(", ")
                    );
                }
            } else if tree.contains_key("default") {
                "default".to_owned()
            } else {
                tree.keys().next().cloned().unwrap_or_default()
            };

            let splits = tree.get(&subset_key).ok_or_else(|| {
                anyhow::anyhow!("subset `{subset_key}` disappeared from parquet response")
            })?;
            let split_key = if splits.contains_key(&spec.split) {
                spec.split.clone()
            } else if !spec.explicit_split {
                splits.keys().next().cloned().ok_or_else(|| {
                    anyhow::anyhow!(
                        "dataset `{}` subset `{subset_key}` has no splits",
                        spec.repo_id
                    )
                })?
            } else {
                let avail: Vec<&str> = splits.keys().map(String::as_str).collect();
                bail!(
                    "dataset `{}` subset `{subset_key}` has no split `{}` (available: {})",
                    spec.repo_id,
                    spec.split,
                    avail.join(", ")
                );
            };

            resolved_subset = subset_key;
            resolved_split = split_key;

            if let Some(urls) = splits.get(&resolved_split) {
                for (i, u) in urls.iter().take(opts.max_shards).enumerate() {
                    let full_url = if u.starts_with("http://") || u.starts_with("https://") {
                        u.clone()
                    } else {
                        format!("{base_str}/{}", u.trim_start_matches('/'))
                    };
                    download_urls.push((format!("shard-{i:05}.parquet"), full_url));
                }
            }
        }
    }

    // 2. Fallback: raw repository file tree (`.parquet` > `.jsonl` > `.csv`).
    if download_urls.is_empty() {
        let tree_api = format!(
            "{base_str}/api/datasets/{}/tree/main?recursive=true",
            spec.repo_id
        );
        let mut req = client.get(&tree_api);
        if let Some(ref tok) = opts.token {
            req = req.header(AUTHORIZATION, bearer_header(tok)?);
        }
        let tree_resp = req
            .send()
            .await
            .with_context(|| format!("failed to query HuggingFace dataset tree `{tree_api}`"))?;
        if !tree_resp.status().is_success() {
            bail!(
                "HuggingFace dataset `{}` could not be resolved (status {}). Set HF_TOKEN if the \
                 dataset is private or gated.",
                spec.repo_id,
                tree_resp.status()
            );
        }
        let entries: Vec<HfTreeEntry> = tree_resp
            .json()
            .await
            .context("failed to parse HuggingFace dataset tree JSON")?;

        let files: Vec<RepoPath> = entries
            .into_iter()
            .filter(|e| e.entry_type.is_empty() || e.entry_type == "file")
            .map(|e| e.path)
            .collect();

        for ext in [".parquet", ".jsonl", ".csv"] {
            let mut matched: Vec<RepoPath> = files
                .iter()
                .filter(|p| p.as_str().to_ascii_lowercase().ends_with(ext))
                .cloned()
                .collect();
            if matched.is_empty() {
                continue;
            }
            matched.sort();
            let split_filtered: Vec<RepoPath> = matched
                .iter()
                .filter(|p| {
                    p.as_str()
                        .to_ascii_lowercase()
                        .contains(&spec.split.to_ascii_lowercase())
                })
                .cloned()
                .collect();
            let chosen = if split_filtered.is_empty() {
                matched
            } else {
                split_filtered
            };
            for (i, rel) in chosen.into_iter().take(opts.max_shards).enumerate() {
                let url =
                    tensa_hub::build_hf_dataset_resolve_url(&base_url, &spec.repo_id, "main", &rel)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                download_urls.push((format!("shard-{i:05}{ext}"), url.to_string()));
            }
            break;
        }
    }

    if download_urls.is_empty() {
        bail!(
            "HuggingFace dataset `{}` yielded no downloadable .parquet, .jsonl, or .csv shards",
            spec.repo_id
        );
    }

    tokio::fs::create_dir_all(&target_dir)
        .await
        .with_context(|| {
            format!(
                "failed to create dataset cache dir {}",
                target_dir.display()
            )
        })?;

    let mut written_files = Vec::with_capacity(download_urls.len());
    for (local_name, url) in &download_urls {
        let local_fname = FileName::parse(local_name).map_err(|e| anyhow::anyhow!("{e}"))?;
        let dest = local_fname.join_to(&target_dir);
        download_shard_atomic(&client, url, &dest, opts.token.as_ref(), base_str).await?;
        written_files.push(local_fname);
    }

    let marker = DatasetCompleteMarker {
        repo_id: spec.repo_id.clone(),
        subset: resolved_subset,
        split: resolved_split,
        files: written_files,
    };
    let marker_tmp = target_dir.join(format!("{DATASET_COMPLETE_MARKER}.part"));
    tokio::fs::write(&marker_tmp, serde_json::to_vec_pretty(&marker)?).await?;
    tokio::fs::rename(&marker_tmp, &marker_path).await?;

    Ok((target_dir, false))
}

async fn download_shard_atomic(
    client: &Client,
    url: &str,
    dest: &Path,
    token: Option<&SecretString>,
    endpoint_base: &str,
) -> Result<()> {
    let mut req = client.get(url);
    // Only send HF_TOKEN to the HuggingFace endpoint itself, not third-party presigned hosts.
    if let Some(tok) = token
        && url.starts_with(endpoint_base)
    {
        req = req.header(AUTHORIZATION, bearer_header(tok)?);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed downloading dataset shard `{url}`"))?;
    if !resp.status().is_success() {
        bail!("shard download `{url}` returned HTTP {}", resp.status());
    }
    let part_path = dest.with_extension("part");
    let mut file = tokio::fs::File::create(&part_path)
        .await
        .with_context(|| format!("failed creating temp shard `{}`", part_path.display()))?;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let data = chunk.with_context(|| format!("stream read failed for `{url}`"))?;
        file.write_all(&data).await?;
    }
    file.flush().await?;
    drop(file);
    tokio::fs::rename(&part_path, dest)
        .await
        .with_context(|| format!("failed committing shard `{}`", dest.display()))?;
    Ok(())
}
