//! Hugging Face Hub cache resolution and automatic weight download for `baidu/Unlimited-SVG`
//! (`clade:RFC-159`).
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::path::{Path, PathBuf};

use tensa_core::CheckpointRoot;
use tensa_hub::{HubOptions, default_hf_cache_dir};
use tensa_model_kit::hub::{ensure_exact_files_model, find_local_model_dir, resolve_required_file};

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

const LEGACY_SUBDIRS: [&str; 1] = ["snapshots/main"];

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
        let resolve = |label: &str| {
            resolve_required_file(&root, dir, label).map_err(|e| EngineError::Hub(e.to_string()))
        };
        Ok(Self {
            root_dir: dir.to_path_buf(),
            config_path: resolve("config.json")?,
            tokenizer_path: resolve("tokenizer.json")?,
            weights_path: resolve("model-00001-of-000001.safetensors")?,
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
    let dir = find_local_model_dir(
        repo_id,
        &default_hf_hub_cache_dir(),
        "main",
        &LEGACY_SUBDIRS,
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
    let mut opts = HubOptions::from_env(None, false);
    opts.user_agent = format!("unlimited-svg-rs/{}", env!("CARGO_PKG_VERSION"));
    let dir = ensure_exact_files_model(spec, &REQUIRED_FILES, &LEGACY_SUBDIRS, &opts)
        .await
        .map_err(|e| EngineError::Hub(e.to_string()))?;
    ModelFiles::from_dir(&dir)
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
