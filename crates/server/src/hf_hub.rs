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

use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use futures_util::StreamExt;
use reqwest::{
    Client, StatusCode,
    header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue},
};
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use url::Url;

/// Default Hugging Face Hub base endpoint.
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

const MAX_SHARDS_DEFAULT: usize = 64;
const MAX_UPLOAD_FILES: usize = 256;
const MAX_UPLOAD_DEPTH: usize = 4;
const MAX_REGULAR_INLINE_BYTES: u64 = 10 * 1024 * 1024;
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
    files: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type", default)]
    entry_type: String,
    path: String,
}

#[derive(Debug, Deserialize)]
struct HfModelInfo {
    sha: String,
    #[serde(default)]
    siblings: Vec<HfModelSibling>,
}

#[derive(Debug, Deserialize)]
struct HfModelSibling {
    rfilename: String,
}

/// Default Hugging Face model hub cache root (`~/.cache/huggingface/hub`).
#[must_use]
pub fn default_hf_models_cache_root() -> PathBuf {
    if let Ok(dir) = std::env::var("HF_HUB_CACHE")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HF_HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join("hub");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("hub");
    }
    std::env::temp_dir().join("tensa-hf-hub")
}

fn should_fetch_causal_lm_file(rel: &str) -> bool {
    if rel.is_empty() || rel.contains("..") || rel.starts_with('/') {
        return false;
    }
    let lower = rel.to_ascii_lowercase();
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

/// Downloads a Hugging Face Causal LM checkpoint into standard
/// `~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/<sha>/` layout (zero Python) when
/// not already cached locally.
///
/// # Errors
///
/// Returns an error if `repo_id` is invalid, offline mode is active without a cached snapshot, or
/// any required file fails to download.
#[allow(clippy::disallowed_methods)]
pub async fn download_hf_model_snapshot(
    repo_id: &str,
    hub_cache_root: &Path,
    opts: &HfDatasetPullOptions,
) -> Result<PathBuf> {
    validate_hf_repo_id(repo_id)?;
    let repo_dir = hub_cache_root.join(format!("models--{}", repo_id.replace('/', "--")));
    let snapshots_dir = repo_dir.join("snapshots");

    // Fast path: reuse any complete existing snapshot on disk.
    if let Ok(rd) = fs::read_dir(&snapshots_dir) {
        let mut dirs: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir() && p.join("config.json").is_file() && p.join("tokenizer.json").is_file()
            })
            .collect();
        dirs.sort();
        if let Some(found) = dirs.pop() {
            return Ok(found);
        }
    }

    if opts.offline {
        bail!(
            "model `{repo_id}` is not cached under `{}` and HF_HUB_OFFLINE is active",
            snapshots_dir.display()
        );
    }

    let base_url = parse_endpoint_url(&opts.endpoint)?;
    let base_str = base_url.as_str().trim_end_matches('/');
    let client = build_http_client()?;

    let meta_url = format!("{base_str}/api/models/{repo_id}/revision/main");
    let mut req = client.get(&meta_url);
    if let Some(ref tok) = opts.token {
        req = req.header(AUTHORIZATION, bearer_header(tok)?);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed querying model metadata `{meta_url}`"))?;
    if !resp.status().is_success() {
        bail!(
            "HuggingFace model `{repo_id}` metadata returned HTTP {}. Set HF_TOKEN if gated.",
            resp.status()
        );
    }
    let info: HfModelInfo = resp
        .json()
        .await
        .context("failed parsing HuggingFace model metadata JSON")?;
    validate_hf_segment("snapshot sha", &info.sha)?;

    let files: Vec<String> = info
        .siblings
        .into_iter()
        .map(|s| s.rfilename)
        .filter(|r| should_fetch_causal_lm_file(r))
        .collect();
    if files.is_empty() {
        bail!("HuggingFace model `{repo_id}` has no downloadable safetensors/config files");
    }

    let snap_dir = snapshots_dir.join(&info.sha);
    tokio::fs::create_dir_all(&snap_dir).await?;

    for rel in &files {
        let dest = snap_dir.join(rel);
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        if tokio::fs::metadata(&dest)
            .await
            .is_ok_and(|m| m.is_file() && m.len() > 0)
        {
            continue;
        }
        let url = format!("{base_str}/{repo_id}/resolve/{}/{rel}", info.sha);
        download_shard_atomic(&client, &url, &dest, opts.token.as_ref(), base_str).await?;
    }

    let refs_dir = repo_dir.join("refs");
    tokio::fs::create_dir_all(&refs_dir).await?;
    let _ = tokio::fs::write(refs_dir.join("main"), &info.sha).await;

    Ok(snap_dir)
}

fn build_http_client() -> Result<Client> {
    Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(180))
        .user_agent(format!("tensa/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .context("failed to build HTTP client for HuggingFace Hub")
}

fn bearer_header(token: &SecretString) -> Result<HeaderValue> {
    let mut val = HeaderValue::from_str(&format!("Bearer {}", token.expose_secret()))
        .context("HF_TOKEN contains invalid HTTP header characters")?;
    val.set_sensitive(true);
    Ok(val)
}

fn parse_endpoint_url(endpoint: &str) -> Result<Url> {
    let url = Url::parse(endpoint.trim_end_matches('/'))
        .with_context(|| format!("invalid HF endpoint URL `{endpoint}`"))?;
    match url.scheme() {
        "https" => Ok(url),
        "http"
            if matches!(
                url.host_str(),
                Some("127.0.0.1" | "localhost" | "[::1]" | "::1")
            ) =>
        {
            Ok(url)
        }
        other => bail!("refusing insecure HF endpoint scheme `{other}` (use https)"),
    }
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
            .all(|f| fs::metadata(target_dir.join(f)).is_ok_and(|m| m.is_file() && m.len() > 0))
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

        let files: Vec<String> = entries
            .into_iter()
            .filter(|e| e.entry_type.is_empty() || e.entry_type == "file")
            .map(|e| e.path)
            .collect();

        for ext in [".parquet", ".jsonl", ".csv"] {
            let mut matched: Vec<String> = files
                .iter()
                .filter(|p| p.to_ascii_lowercase().ends_with(ext))
                .cloned()
                .collect();
            if matched.is_empty() {
                continue;
            }
            matched.sort();
            let split_filtered: Vec<String> = matched
                .iter()
                .filter(|p| {
                    p.to_ascii_lowercase()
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
                let encoded_rel = rel.trim_start_matches('/');
                let url = format!(
                    "{base_str}/datasets/{}/resolve/main/{encoded_rel}",
                    spec.repo_id
                );
                download_urls.push((format!("shard-{i:05}{ext}"), url));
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
        let dest = target_dir.join(local_name);
        download_shard_atomic(&client, url, &dest, opts.token.as_ref(), base_str).await?;
        written_files.push(local_name.clone());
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

// ===========================================================================
// Stage 3: Hugging Face Hub One-Click Push (`tensa push` & `--push-to-hub`)
// ===========================================================================

/// Options for pushing a local model/adapter directory or dataset file/directory to HuggingFace
/// Hub.
#[derive(Debug, Clone)]
pub struct PushHubOptions {
    /// Local file or directory to upload.
    pub source_path: PathBuf,
    /// Target Hugging Face repository ID (`owner/name`).
    pub repo_id: String,
    /// `true` to push as a dataset repo (`datasets/<repo_id>`), `false` for a model repo.
    pub is_dataset: bool,
    /// Create repository as private if it does not yet exist.
    pub private: bool,
    /// Commit summary message.
    pub commit_message: String,
    /// Hugging Face Hub endpoint (`HF_ENDPOINT` or `https://huggingface.co`).
    pub endpoint: String,
    /// Required Hugging Face write token (`HF_TOKEN`).
    pub token: SecretString,
}

/// Summary of a completed Hugging Face Hub push.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PushHubReport {
    /// Target repository ID (`owner/name`).
    pub repo_id: String,
    /// Public/private repository web URL.
    pub repo_url: String,
    /// Commit URL returned by the Hub API (if provided).
    pub commit_url: Option<String>,
    /// Number of regular inline files committed.
    pub regular_files: usize,
    /// Number of LFS files uploaded and committed.
    pub lfs_files: usize,
    /// Total bytes uploaded across all files.
    pub total_bytes: u64,
}

#[derive(Debug)]
struct LocalUploadFile {
    rel_path: String,
    abs_path: PathBuf,
    size: u64,
}

#[derive(Debug, Deserialize)]
struct PreuploadResponse {
    files: Vec<PreuploadFileDecision>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PreuploadFileDecision {
    path: String,
    upload_mode: String,
    #[serde(default)]
    should_ignore: bool,
}

#[derive(Debug, Deserialize)]
struct LfsBatchResponse {
    objects: Vec<LfsBatchObject>,
}

#[derive(Debug, Deserialize)]
struct LfsBatchObject {
    oid: String,
    #[serde(default)]
    actions: Option<LfsBatchActions>,
    #[serde(default)]
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct LfsBatchActions {
    #[serde(default)]
    upload: Option<LfsActionTarget>,
    #[serde(default)]
    verify: Option<LfsActionTarget>,
}

#[derive(Debug, Deserialize)]
struct LfsActionTarget {
    href: String,
    #[serde(default)]
    header: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CommitResponse {
    #[serde(default)]
    commit_url: Option<String>,
}

/// Synchronous wrapper around [`push_to_hf_hub`] for CLI commands (`tensa push`, `--push-to-hub`).
pub fn push_to_hf_hub_blocking(opts: &PushHubOptions) -> Result<PushHubReport> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to initialize async runtime for HuggingFace push")?;
    rt.block_on(push_to_hf_hub(opts))
}

/// Resolves the Hugging Face write token from the given environment variable (default `HF_TOKEN`).
pub fn require_hf_token(env_name: &str) -> Result<SecretString> {
    let val = std::env::var(env_name).unwrap_or_default();
    if val.trim().is_empty() {
        bail!(
            "missing HuggingFace write token: set `{env_name}` (create a write token at \
             https://huggingface.co/settings/tokens)"
        );
    }
    Ok(SecretString::from(val.trim().to_owned()))
}

/// Uploads a local adapter/model directory or dataset file/directory to Hugging Face Hub using
/// pure Rust (`POST /api/repos/create` -> `/preupload/main` -> Git-LFS batch PUT -> `/commit/main`
/// NDJSON).
#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub async fn push_to_hf_hub(opts: &PushHubOptions) -> Result<PushHubReport> {
    let (owner, name) = validate_hf_repo_id(&opts.repo_id)?;
    let base_url = parse_endpoint_url(&opts.endpoint)?;
    let base_str = base_url.as_str().trim_end_matches('/');

    let files = collect_upload_files(&opts.source_path)?;
    if files.is_empty() {
        bail!("nothing to push at `{}`", opts.source_path.display());
    }

    let client = build_http_client()?;
    let auth = bearer_header(&opts.token)?;
    let repo_type = if opts.is_dataset { "dataset" } else { "model" };
    let type_plural = if opts.is_dataset {
        "datasets"
    } else {
        "models"
    };

    // 1. Ensure repository exists (409 Conflict = already exists -> OK).
    let create_url = format!("{base_str}/api/repos/create");
    let create_body = serde_json::json!({
        "type": repo_type,
        "name": name,
        "organization": owner,
        "private": opts.private,
    });
    let create_resp = client
        .post(&create_url)
        .header(AUTHORIZATION, auth.clone())
        .json(&create_body)
        .send()
        .await
        .with_context(|| format!("failed to create HuggingFace repo `{}`", opts.repo_id))?;
    if !create_resp.status().is_success() && create_resp.status() != StatusCode::CONFLICT {
        let status = create_resp.status();
        let body = create_resp.text().await.unwrap_or_default();
        bail!(
            "failed to create HuggingFace {repo_type} repo `{}` (HTTP {status}): {body}",
            opts.repo_id
        );
    }

    // 2. Preupload classification (regular inline vs LFS).
    let mut preupload_files = Vec::with_capacity(files.len());
    for f in &files {
        let sample = read_file_sample_b64(&f.abs_path)?;
        preupload_files.push(serde_json::json!({
            "path": f.rel_path,
            "size": f.size,
            "sample": sample,
        }));
    }
    let preupload_url = format!(
        "{base_str}/api/{type_plural}/{}/preupload/main",
        opts.repo_id
    );
    let pre_resp = client
        .post(&preupload_url)
        .header(AUTHORIZATION, auth.clone())
        .json(&serde_json::json!({ "files": preupload_files }))
        .send()
        .await
        .with_context(|| format!("preupload request failed for `{}`", opts.repo_id))?;
    if !pre_resp.status().is_success() {
        let status = pre_resp.status();
        let body = pre_resp.text().await.unwrap_or_default();
        bail!("HuggingFace preupload failed (HTTP {status}): {body}");
    }
    let pre_parsed: PreuploadResponse = pre_resp
        .json()
        .await
        .context("failed to parse HuggingFace preupload JSON")?;

    let mut decisions: BTreeMap<String, PreuploadFileDecision> = BTreeMap::new();
    for d in pre_parsed.files {
        decisions.insert(d.path.clone(), d);
    }

    // Partition into LFS vs regular files.
    let mut lfs_entries: Vec<(&LocalUploadFile, String)> = Vec::new();
    let mut regular_entries: Vec<&LocalUploadFile> = Vec::new();

    for f in &files {
        let decision = decisions.get(&f.rel_path);
        if decision.is_some_and(|d| d.should_ignore) {
            continue;
        }
        let is_lfs = decision.is_some_and(|d| d.upload_mode.eq_ignore_ascii_case("lfs"))
            || f.size > MAX_REGULAR_INLINE_BYTES;
        if is_lfs {
            let oid = sha256_file_hex(&f.abs_path)?;
            lfs_entries.push((f, oid));
        } else {
            regular_entries.push(f);
        }
    }

    // 3. Upload LFS objects via Git-LFS batch API.
    if !lfs_entries.is_empty() {
        let lfs_prefix = if opts.is_dataset { "datasets/" } else { "" };
        let batch_url = format!(
            "{base_str}/{lfs_prefix}{}.git/info/lfs/objects/batch",
            opts.repo_id
        );
        let batch_objs: Vec<serde_json::Value> = lfs_entries
            .iter()
            .map(|(f, oid)| serde_json::json!({ "oid": oid, "size": f.size }))
            .collect();
        let batch_resp = client
            .post(&batch_url)
            .header(AUTHORIZATION, auth.clone())
            .header(ACCEPT, "application/vnd.git-lfs+json")
            .header(CONTENT_TYPE, "application/vnd.git-lfs+json")
            .json(&serde_json::json!({
                "operation": "upload",
                "transfers": ["basic"],
                "hash_algo": "sha256",
                "objects": batch_objs,
            }))
            .send()
            .await
            .with_context(|| format!("LFS batch request failed at `{batch_url}`"))?;
        if !batch_resp.status().is_success() {
            let status = batch_resp.status();
            let body = batch_resp.text().await.unwrap_or_default();
            bail!("HuggingFace LFS batch API failed (HTTP {status}): {body}");
        }
        let batch: LfsBatchResponse = batch_resp
            .json()
            .await
            .context("failed to parse LFS batch JSON")?;

        let mut by_oid: BTreeMap<&str, &LocalUploadFile> = BTreeMap::new();
        for (f, oid) in &lfs_entries {
            by_oid.insert(oid.as_str(), *f);
        }

        for obj in batch.objects {
            if let Some(err) = obj.error {
                bail!("LFS batch rejected object `{}`: {err}", obj.oid);
            }
            let Some(file) = by_oid.get(obj.oid.as_str()).copied() else {
                continue;
            };
            if let Some(actions) = obj.actions {
                if let Some(upload) = actions.upload {
                    let bytes = tokio::fs::read(&file.abs_path).await?;
                    let mut headers = HeaderMap::new();
                    for (k, v) in &upload.header {
                        if let (Ok(hn), Ok(hv)) = (
                            HeaderName::from_bytes(k.as_bytes()),
                            HeaderValue::from_str(v),
                        ) {
                            headers.insert(hn, hv);
                        }
                    }
                    let put_resp = client
                        .put(&upload.href)
                        .headers(headers)
                        .body(bytes)
                        .send()
                        .await
                        .with_context(|| {
                            format!("LFS upload PUT failed for `{}`", file.rel_path)
                        })?;
                    if !put_resp.status().is_success() {
                        let status = put_resp.status();
                        let body = put_resp.text().await.unwrap_or_default();
                        bail!(
                            "LFS upload PUT failed for `{}` (HTTP {status}): {body}",
                            file.rel_path
                        );
                    }
                }
                if let Some(verify) = actions.verify {
                    let mut headers = HeaderMap::new();
                    for (k, v) in &verify.header {
                        if let (Ok(hn), Ok(hv)) = (
                            HeaderName::from_bytes(k.as_bytes()),
                            HeaderValue::from_str(v),
                        ) {
                            headers.insert(hn, hv);
                        }
                    }
                    let ver_resp = client
                        .post(&verify.href)
                        .headers(headers)
                        .json(&serde_json::json!({ "oid": obj.oid, "size": file.size }))
                        .send()
                        .await
                        .with_context(|| format!("LFS verify failed for `{}`", file.rel_path))?;
                    if !ver_resp.status().is_success() {
                        let status = ver_resp.status();
                        let body = ver_resp.text().await.unwrap_or_default();
                        bail!(
                            "LFS verify failed for `{}` (HTTP {status}): {body}",
                            file.rel_path
                        );
                    }
                }
            }
        }
    }

    // 4. Commit all files atomically via NDJSON.
    let mut ndjson = String::new();
    let header_line = serde_json::json!({
        "key": "header",
        "value": {
            "summary": opts.commit_message,
            "description": format!("Uploaded by tensa {}", env!("CARGO_PKG_VERSION")),
        }
    });
    ndjson.push_str(&serde_json::to_string(&header_line)?);
    ndjson.push('\n');

    let mut total_bytes = 0_u64;
    for f in &regular_entries {
        let bytes = tokio::fs::read(&f.abs_path).await?;
        total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        let content_b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let line = serde_json::json!({
            "key": "file",
            "value": {
                "content": content_b64,
                "path": f.rel_path,
                "encoding": "base64",
            }
        });
        ndjson.push_str(&serde_json::to_string(&line)?);
        ndjson.push('\n');
    }
    for (f, oid) in &lfs_entries {
        total_bytes = total_bytes.saturating_add(f.size);
        let line = serde_json::json!({
            "key": "lfsFile",
            "value": {
                "path": f.rel_path,
                "algo": "sha256",
                "oid": oid,
                "size": f.size,
            }
        });
        ndjson.push_str(&serde_json::to_string(&line)?);
        ndjson.push('\n');
    }

    let commit_url = format!("{base_str}/api/{type_plural}/{}/commit/main", opts.repo_id);
    let commit_resp = client
        .post(&commit_url)
        .header(AUTHORIZATION, auth)
        .header(CONTENT_TYPE, "application/x-ndjson")
        .body(ndjson)
        .send()
        .await
        .with_context(|| format!("HuggingFace commit request failed for `{}`", opts.repo_id))?;
    if !commit_resp.status().is_success() {
        let status = commit_resp.status();
        let body = commit_resp.text().await.unwrap_or_default();
        bail!("HuggingFace commit failed (HTTP {status}): {body}");
    }
    let commit_parsed: CommitResponse = commit_resp
        .json()
        .await
        .unwrap_or(CommitResponse { commit_url: None });

    let repo_url = if opts.is_dataset {
        format!("{base_str}/datasets/{}", opts.repo_id)
    } else {
        format!("{base_str}/{}", opts.repo_id)
    };

    Ok(PushHubReport {
        repo_id: opts.repo_id.clone(),
        repo_url,
        commit_url: commit_parsed.commit_url,
        regular_files: regular_entries.len(),
        lfs_files: lfs_entries.len(),
        total_bytes,
    })
}

#[allow(clippy::disallowed_methods)]
fn collect_upload_files(source: &Path) -> Result<Vec<LocalUploadFile>> {
    let meta = fs::metadata(source)
        .with_context(|| format!("push source `{}` does not exist", source.display()))?;
    if meta.is_file() {
        let name = source
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| anyhow::anyhow!("invalid source filename `{}`", source.display()))?;
        return Ok(vec![LocalUploadFile {
            rel_path: name.to_owned(),
            abs_path: source.to_path_buf(),
            size: meta.len(),
        }]);
    }
    if !meta.is_dir() {
        bail!(
            "push source `{}` is neither a regular file nor directory",
            source.display()
        );
    }

    let mut out = Vec::new();
    walk_upload_dir(source, source, 0, &mut out)?;
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

#[allow(clippy::disallowed_methods)]
fn walk_upload_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<LocalUploadFile>,
) -> Result<()> {
    if depth > MAX_UPLOAD_DEPTH {
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let sm = fs::symlink_metadata(&p)?;
        if sm.file_type().is_symlink() {
            continue;
        }
        if sm.is_dir() {
            walk_upload_dir(root, &p, depth + 1, out)?;
        } else if sm.is_file() {
            if out.len() >= MAX_UPLOAD_FILES {
                bail!("push directory exceeds maximum file limit ({MAX_UPLOAD_FILES})");
            }
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.push(LocalUploadFile {
                rel_path: rel,
                abs_path: p,
                size: sm.len(),
            });
        }
    }
    Ok(())
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn read_file_sample_b64(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut buf = [0_u8; 512];
    let n = file.read(&mut buf)?;
    let sample = buf.get(..n).unwrap_or(&[]);
    Ok(base64::engine::general_purpose::STANDARD.encode(sample))
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..n) {
            hasher.update(chunk);
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use std::sync::{Arc, Mutex};

    use axum::{
        Json, Router,
        body::Bytes,
        extract::State,
        http::StatusCode,
        routing::{get, post, put},
    };

    use super::*;

    #[test]
    fn test_should_parse_and_validate_hf_dataset_specs() {
        assert_eq!(HfDatasetSpec::parse("./local.jsonl").unwrap(), None);

        let s1 = HfDatasetSpec::parse("hf:tatsu-lab/alpaca")
            .unwrap()
            .unwrap();
        assert_eq!(s1.repo_id, "tatsu-lab/alpaca");
        assert_eq!(s1.subset, None);
        assert_eq!(s1.split, "train");
        assert!(!s1.explicit_split);

        let s2 = HfDatasetSpec::parse("hf:HuggingFaceH4/ultrafeedback_binarized:train_prefs")
            .unwrap()
            .unwrap();
        assert_eq!(s2.repo_id, "HuggingFaceH4/ultrafeedback_binarized");
        assert_eq!(s2.subset, None);
        assert_eq!(s2.split, "train_prefs");
        assert!(s2.explicit_split);

        let s3 = HfDatasetSpec::parse("hf:openai/gsm8k:main:test")
            .unwrap()
            .unwrap();
        assert_eq!(s3.repo_id, "openai/gsm8k");
        assert_eq!(s3.subset.as_deref(), Some("main"));
        assert_eq!(s3.split, "test");

        // Reject traversal and invalid URIs
        assert!(HfDatasetSpec::parse("hf:../evil/repo").is_err());
        assert!(HfDatasetSpec::parse("hf:org/repo:../split").is_err());
        assert!(HfDatasetSpec::parse("hf:no_slash").is_err());
        assert!(HfDatasetSpec::parse("hf:a/b:c:d:e").is_err());
    }

    #[tokio::test]
    async fn test_should_pull_hf_dataset_parquet_and_reuse_offline_cache() {
        let payload = b"PAR1fake-parquet-bytes-for-download-testPAR1".to_vec();
        let payload_clone = payload.clone();

        let app = Router::new()
            .route(
                "/api/datasets/demo/tiny/parquet",
                get(|| async {
                    Json(serde_json::json!({
                        "default": {
                            "train": ["/shards/0000.parquet"]
                        }
                    }))
                }),
            )
            .route(
                "/shards/0000.parquet",
                get(move || {
                    let data = payload_clone.clone();
                    async move { data }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let cache_dir = tempfile::tempdir().unwrap();
        let spec = HfDatasetSpec::parse("hf:demo/tiny").unwrap().unwrap();
        let opts = HfDatasetPullOptions {
            endpoint: format!("http://{addr}"),
            token: None,
            cache_root: cache_dir.path().to_path_buf(),
            offline: false,
            max_shards: 8,
        };

        let (dir1, from_cache1) = resolve_or_download_hf_dataset(&spec, &opts).await.unwrap();
        assert!(!from_cache1);
        assert_eq!(fs::read(dir1.join("shard-00000.parquet")).unwrap(), payload);

        // Second call in offline mode must hit local cache with zero network traffic.
        let mut offline_opts = opts.clone();
        offline_opts.offline = true;
        let (dir2, from_cache2) = resolve_or_download_hf_dataset(&spec, &offline_opts)
            .await
            .unwrap();
        assert!(from_cache2);
        assert_eq!(dir1, dir2);

        server.abort();
    }

    #[derive(Default)]
    struct MockHubState {
        created: bool,
        lfs_uploaded_bytes: usize,
        commit_ndjson: String,
    }

    #[tokio::test]
    async fn test_should_push_regular_and_lfs_files_to_hf_hub() {
        let state = Arc::new(Mutex::new(MockHubState::default()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let base_for_lfs = base_url.clone();

        let app = Router::new()
            .route(
                "/api/repos/create",
                post(|State(st): State<Arc<Mutex<MockHubState>>>| async move {
                    st.lock().unwrap().created = true;
                    (StatusCode::OK, Json(serde_json::json!({ "url": "ok" })))
                }),
            )
            .route(
                "/api/models/alice/demo-lora/preupload/main",
                post(|Json(body): Json<serde_json::Value>| async move {
                    let files = body["files"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|f| {
                            let path = f["path"].as_str().unwrap();
                            let mode = if path.ends_with(".safetensors") {
                                "lfs"
                            } else {
                                "regular"
                            };
                            serde_json::json!({
                                "path": path,
                                "uploadMode": mode,
                                "shouldIgnore": false,
                            })
                        })
                        .collect::<Vec<_>>();
                    Json(serde_json::json!({ "files": files }))
                }),
            )
            .route(
                "/alice/demo-lora.git/info/lfs/objects/batch",
                post(move |Json(body): Json<serde_json::Value>| {
                    let b = base_for_lfs.clone();
                    async move {
                        let objs = body["objects"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|o| {
                                let oid = o["oid"].as_str().unwrap();
                                serde_json::json!({
                                    "oid": oid,
                                    "size": o["size"],
                                    "actions": {
                                        "upload": {
                                            "href": format!("{b}/s3/upload/{oid}"),
                                            "header": { "X-Test": "1" }
                                        }
                                    }
                                })
                            })
                            .collect::<Vec<_>>();
                        Json(serde_json::json!({ "objects": objs }))
                    }
                }),
            )
            .route(
                "/s3/upload/{oid}",
                put(
                    |State(st): State<Arc<Mutex<MockHubState>>>, body: Bytes| async move {
                        st.lock().unwrap().lfs_uploaded_bytes += body.len();
                        StatusCode::OK
                    },
                ),
            )
            .route(
                "/api/models/alice/demo-lora/commit/main",
                post(
                    |State(st): State<Arc<Mutex<MockHubState>>>, body: String| async move {
                        st.lock().unwrap().commit_ndjson = body;
                        Json(serde_json::json!({
                            "commitUrl": "http://mock/alice/demo-lora/commit/abc123"
                        }))
                    },
                ),
            )
            .with_state(Arc::clone(&state));

        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let src = tempfile::tempdir().unwrap();
        fs::write(
            src.path().join("adapter_config.json"),
            r#"{"r":16,"lora_alpha":32}"#,
        )
        .unwrap();
        let weights = vec![42_u8; 2048];
        fs::write(src.path().join("adapter_model.safetensors"), &weights).unwrap();
        // Hidden file must be skipped automatically.
        fs::write(src.path().join(".DS_Store"), b"ignore").unwrap();

        let report = push_to_hf_hub(&PushHubOptions {
            source_path: src.path().to_path_buf(),
            repo_id: "alice/demo-lora".to_owned(),
            is_dataset: false,
            private: true,
            commit_message: "Upload trained LoRA".to_owned(),
            endpoint: base_url,
            token: SecretString::from("hf_test_token".to_owned()),
        })
        .await
        .unwrap();

        assert_eq!(report.regular_files, 1);
        assert_eq!(report.lfs_files, 1);
        assert_eq!(
            report.commit_url.as_deref(),
            Some("http://mock/alice/demo-lora/commit/abc123")
        );

        let guard = state.lock().unwrap();
        assert!(guard.created);
        assert_eq!(guard.lfs_uploaded_bytes, 2048);
        assert!(guard.commit_ndjson.contains("\"key\":\"file\""));
        assert!(guard.commit_ndjson.contains("\"key\":\"lfsFile\""));
        assert!(!guard.commit_ndjson.contains(".DS_Store"));

        server.abort();
    }

    #[tokio::test]
    async fn test_should_auto_download_model_snapshot_and_hit_offline_cache() {
        let app = Router::new()
            .route(
                "/api/models/demo/mini-lm/revision/main",
                get(|| async {
                    Json(serde_json::json!({
                        "sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "siblings": [
                            { "rfilename": "config.json" },
                            { "rfilename": "tokenizer.json" },
                            { "rfilename": "model.safetensors" },
                            { "rfilename": "README.md" }
                        ]
                    }))
                }),
            )
            .route(
                "/demo/mini-lm/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/{file}",
                get(
                    |axum::extract::Path(file): axum::extract::Path<String>| async move {
                        format!("bytes-for-{file}")
                    },
                ),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let hub_root = tempfile::tempdir().unwrap();
        let opts = HfDatasetPullOptions {
            endpoint: format!("http://{addr}"),
            token: None,
            cache_root: hub_root.path().to_path_buf(),
            offline: false,
            max_shards: 8,
        };

        let snap1 = download_hf_model_snapshot("demo/mini-lm", hub_root.path(), &opts)
            .await
            .unwrap();
        assert!(snap1.join("config.json").is_file());
        assert!(snap1.join("tokenizer.json").is_file());
        assert!(snap1.join("model.safetensors").is_file());
        assert!(!snap1.join("README.md").exists());

        let mut offline_opts = opts.clone();
        offline_opts.offline = true;
        let snap2 = download_hf_model_snapshot("demo/mini-lm", hub_root.path(), &offline_opts)
            .await
            .unwrap();
        assert_eq!(snap1, snap2);

        server.abort();
    }
}
