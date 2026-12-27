//! Hugging Face Hub cache resolution and automatic weight download for `baidu/Unlimited-SVG`
//! (`clade:RFC-159`).
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::path::{Path, PathBuf};

use tensa_core::{CheckpointRoot, FileName, RepoPath};
use tensa_hub::{
    DownloadFilter, HubOptions, default_hf_cache_dir, download_exact_files_to_dir,
    download_repo_files, find_cached_snapshot_with_legacy, repo_cache_dirname, validate_repo_id,
};

use crate::{
    core::DEFAULT_MODEL_REPO,
    engine::error::{EngineError, Result},
};

/// Required files for offline native Metal 4 inference of `baidu/Unlimited-SVG`.
const REQUIRED_FILES: [&str; 3] = [
    "config.json",
    "tokenizer.json",
    "model-00001-of-000001.safetensors",
];

/// Resolved local paths to model artifacts.
#[derive(Debug, Clone)]
pub struct ModelFiles {
    /// Directory containing the snapshot files.
    pub root_dir: PathBuf,
    /// Path to `config.json`.
    pub config_path: PathBuf,
    /// Path to `tokenizer.json`.
    pub tokenizer_path: PathBuf,
    /// Path to `model-00001-of-000001.safetensors`.
    pub weights_path: PathBuf,
}

impl ModelFiles {
    /// Builds [`ModelFiles`] from a local directory after verifying all required files exist
    /// within allowed checkpoint roots.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Hub`] if any required artifact is missing or escapes allowed roots.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let root = CheckpointRoot::open(dir).map_err(|e| EngineError::Hub(e.to_string()))?;
        let resolve = |label: &str| -> Result<PathBuf> {
            let fname = FileName::parse(label).map_err(|e| EngineError::Hub(e.to_string()))?;
            root.resolve_optional_file(&fname)
                .map_err(|e| EngineError::Hub(e.to_string()))?
                .filter(|p| p.is_file())
                .ok_or_else(|| {
                    EngineError::Hub(format!(
                        "missing required model file '{label}' in {}",
                        dir.display()
                    ))
                })
        };
        let config_path = resolve("config.json")?;
        let tokenizer_path = resolve("tokenizer.json")?;
        let weights_path = resolve("model-00001-of-000001.safetensors")?;
        Ok(Self {
            root_dir: dir.to_path_buf(),
            config_path,
            tokenizer_path,
            weights_path,
        })
    }
}

/// Returns the standard Hugging Face Hub cache directory (`HF_HUB_CACHE` /
/// `HUGGINGFACE_HUB_CACHE` / `HF_HOME/hub` / `~/.cache/huggingface/hub`).
#[must_use]
pub fn default_hf_hub_cache_dir() -> PathBuf {
    default_hf_cache_dir()
}

/// Searches local Hugging Face Hub snapshots for a complete cached copy of `repo_id`, preserving
/// read-only compatibility with legacy `snapshots/main` layouts.
#[must_use]
pub fn find_cached_snapshot(repo_id: &str) -> Option<ModelFiles> {
    let dir = find_cached_snapshot_with_legacy(
        &default_hf_hub_cache_dir(),
        repo_id,
        "main",
        &["snapshots/main"],
        |candidate| ModelFiles::from_dir(candidate).is_ok(),
    )?;
    ModelFiles::from_dir(&dir).ok()
}

/// Resolves a model specification that may be either an existing local directory or a Hugging Face
/// repository ID (default `baidu/Unlimited-SVG`). Checks local cache first; downloads missing
/// files into `~/.cache/huggingface/hub` if needed.
///
/// # Errors
///
/// Returns [`EngineError::Hub`] on network or filesystem failures.
pub async fn resolve_or_download(model_ref: Option<&str>) -> Result<ModelFiles> {
    let spec = model_ref.unwrap_or(DEFAULT_MODEL_REPO);
    let as_path = Path::new(spec);
    if as_path.is_dir() {
        return ModelFiles::from_dir(as_path);
    }
    if let Some(cached) = find_cached_snapshot(spec) {
        tracing::info!(dir = %cached.root_dir.display(), "using cached Hugging Face model snapshot");
        return Ok(cached);
    }
    download_from_hub(spec).await
}

/// Resolves a model synchronously from a local directory or existing Hugging Face cache (no
/// network).
///
/// # Errors
///
/// Returns [`EngineError::Hub`] if not present locally.
pub fn resolve_local_only(model_ref: Option<&str>) -> Result<ModelFiles> {
    let spec = model_ref.unwrap_or(DEFAULT_MODEL_REPO);
    let as_path = Path::new(spec);
    if as_path.is_dir() {
        return ModelFiles::from_dir(as_path);
    }
    find_cached_snapshot(spec).ok_or_else(|| {
        EngineError::Hub(format!(
            "model '{spec}' not found in local Hugging Face cache ({}); run `unlimited-svg \
             download` or use async `SvgEngine::from_pretrained`",
            default_hf_hub_cache_dir().display()
        ))
    })
}

async fn download_from_hub(repo_id: &str) -> Result<ModelFiles> {
    validate_repo_id(repo_id).map_err(|e| EngineError::Hub(e.to_string()))?;
    let mut opts = HubOptions::from_env(None, false);
    opts.user_agent = format!("unlimited-svg-rs/{}", env!("CARGO_PKG_VERSION"));
    let cache_dir = opts.resolved_cache_dir();

    // Prefer canonical `snapshots/<sha>` + `blobs/` download via HF API; fall back to direct
    // `/resolve/main/` download into `snapshots/main` for minimal mirrors without `/api/models/`.
    if let Ok(downloaded) = download_repo_files(
        repo_id,
        &cache_dir,
        &opts,
        DownloadFilter::ExactFiles(&REQUIRED_FILES),
    )
    .await
    {
        return ModelFiles::from_dir(&downloaded.snapshot_dir);
    }

    let target_dir = cache_dir
        .join(repo_cache_dirname(repo_id))
        .join("snapshots")
        .join("main");
    let specs: Vec<(&str, RepoPath, u64)> = REQUIRED_FILES
        .iter()
        .map(|f| {
            let rp = RepoPath::parse(f).map_err(|e| EngineError::Hub(e.to_string()))?;
            Ok((*f, rp, 0))
        })
        .collect::<Result<_>>()?;
    download_exact_files_to_dir(repo_id, &specs, &target_dir, &opts, |_, _, _| {})
        .await
        .map_err(|e| EngineError::Hub(e.to_string()))?;

    ModelFiles::from_dir(&target_dir)
}
