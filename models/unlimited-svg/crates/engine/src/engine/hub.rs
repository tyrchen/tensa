//! Hugging Face Hub cache resolution and automatic weight download for `baidu/Unlimited-SVG`.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};

use crate::{
    core::DEFAULT_MODEL_REPO,
    engine::error::{EngineError, Result},
};

/// Required files for offline native Metal 4 inference of `baidu/Unlimited-SVG`.
const REQUIRED_FILES: &[&str] = &[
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
    /// Builds [`ModelFiles`] from a local directory after verifying all required files exist.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Hub`] if any required artifact is missing.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let tokenizer_path = dir.join("tokenizer.json");
        let weights_path = dir.join("model-00001-of-000001.safetensors");
        for (label, p) in [
            ("config.json", &config_path),
            ("tokenizer.json", &tokenizer_path),
            ("model-00001-of-000001.safetensors", &weights_path),
        ] {
            if !p.is_file() {
                return Err(EngineError::Hub(format!(
                    "missing required model file '{label}' in {}",
                    dir.display()
                )));
            }
        }
        Ok(Self {
            root_dir: dir.to_path_buf(),
            config_path,
            tokenizer_path,
            weights_path,
        })
    }
}

/// Returns the standard Hugging Face Hub cache directory (`HF_HUB_CACHE` / `HF_HOME` /
/// `~/.cache/huggingface/hub`).
#[must_use]
pub fn default_hf_hub_cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("HUGGINGFACE_HUB_CACHE")
        && !p.is_empty()
    {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("HF_HOME")
        && !p.is_empty()
    {
        return PathBuf::from(p).join("hub");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home)
        .join(".cache")
        .join("huggingface")
        .join("hub")
}

/// Searches local Hugging Face Hub snapshots for a complete cached copy of `repo_id`.
#[must_use]
pub fn find_cached_snapshot(repo_id: &str) -> Option<ModelFiles> {
    let slug = format!("models--{}", repo_id.replace('/', "--"));
    let snapshots_dir = default_hf_hub_cache_dir().join(slug).join("snapshots");
    let entries = fs::read_dir(&snapshots_dir).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| p.is_dir())
        .collect();
    candidates.sort();
    for dir in candidates.into_iter().rev() {
        if let Ok(files) = ModelFiles::from_dir(&dir) {
            return Some(files);
        }
    }
    None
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
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_owned());
    let endpoint = endpoint.trim_end_matches('/');

    let slug = format!("models--{}", repo_id.replace('/', "--"));
    let target_dir = default_hf_hub_cache_dir()
        .join(slug)
        .join("snapshots")
        .join("main");
    fs::create_dir_all(&target_dir)?;

    let mut client_builder = reqwest::Client::builder().user_agent("unlimited-svg-rs/0.1.0");
    if let Ok(token) =
        std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        && !token.is_empty()
    {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {token}")) {
            headers.insert(reqwest::header::AUTHORIZATION, val);
            client_builder = client_builder.default_headers(headers);
        }
    }
    let client = client_builder
        .build()
        .map_err(|e| EngineError::Hub(format!("failed to build HTTP client: {e}")))?;

    for filename in REQUIRED_FILES {
        let dest = target_dir.join(filename);
        if dest.is_file() {
            continue;
        }
        let url = format!("{endpoint}/{repo_id}/resolve/main/{filename}");
        let tmp = target_dir.join(format!("{filename}.part"));
        let resume_from = tmp.metadata().map(|m| m.len()).unwrap_or(0);

        tracing::info!(%url, resume_from, "downloading model artifact");
        let mut req = client.get(&url);
        if resume_from > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={resume_from}-"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| EngineError::Hub(format!("request failed for {url}: {e}")))?;
        if !resp.status().is_success() && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
            return Err(EngineError::Hub(format!(
                "HTTP {} downloading {url}",
                resp.status()
            )));
        }

        let is_resumed = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        let total = resp
            .content_length()
            .map(|l| if is_resumed { l + resume_from } else { l });
        let pb = total.map_or_else(ProgressBar::new_spinner, ProgressBar::new);
        if let Ok(style) = ProgressStyle::with_template(
            "{msg} [{bar:36.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, {eta})",
        ) {
            pb.set_style(style.progress_chars("##-"));
        }
        pb.set_message((*filename).to_owned());
        if is_resumed {
            pb.set_position(resume_from);
        }

        let mut file = if is_resumed {
            fs::OpenOptions::new().append(true).open(&tmp)?
        } else {
            File::create(&tmp)?
        };

        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk
                .map_err(|e| EngineError::Hub(format!("stream read error for {filename}: {e}")))?;
            file.write_all(&bytes)?;
            pb.inc(bytes.len() as u64);
        }
        file.flush()?;
        pb.finish_with_message(format!("downloaded {filename}"));
        fs::rename(&tmp, &dest)?;
    }

    ModelFiles::from_dir(&target_dir)
}
