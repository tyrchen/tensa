//! Hugging Face Hub cache resolution and resumable HTTP Range downloader for
//! `CohereLabs/cohere-transcribe-2.0-nano` and `CohereLabs/cohere-transcribe-2.0`.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::BTreeSet,
    io::Write as _,
    path::{Path, PathBuf},
    time::Duration,
};

use futures_util::StreamExt as _;
use indicatif::{ProgressBar, ProgressStyle};
use serde::Deserialize;

use crate::engine::EngineError;

const BASE_FILES: [&str; 4] = [
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "alignment_tokenizer/tokenizer.json",
];

#[derive(Debug, Deserialize)]
struct ShardIndex {
    weight_map: std::collections::HashMap<String, String>,
}

/// Returns the standard Hugging Face Hub cache directory (`HF_HOME/hub` or
/// `~/.cache/huggingface/hub`).
#[must_use]
pub fn hf_hub_cache_dir() -> PathBuf {
    if let Ok(hf_home) = std::env::var("HF_HOME")
        && !hf_home.trim().is_empty()
    {
        return PathBuf::from(hf_home.trim()).join("hub");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home).join(".cache/huggingface/hub")
}

/// Attempts to locate an already-cached local snapshot for `model_id` without network access.
#[must_use]
pub fn find_local_snapshot(model_id: &str) -> Option<PathBuf> {
    let as_path = Path::new(model_id);
    if as_path.is_dir() && is_complete_snapshot(as_path) {
        return Some(as_path.to_path_buf());
    }
    let repo_dir = hf_hub_cache_dir().join(format!("models--{}", model_id.replace('/', "--")));
    let snapshots = repo_dir.join("snapshots");
    if let Ok(entries) = std::fs::read_dir(snapshots) {
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        for dir in dirs.into_iter().rev() {
            if is_complete_snapshot(&dir) {
                return Some(dir);
            }
        }
    }
    let fallback = repo_dir.join("local");
    if fallback.is_dir() && is_complete_snapshot(&fallback) {
        return Some(fallback);
    }
    None
}

fn is_complete_snapshot(dir: &Path) -> bool {
    if !BASE_FILES.iter().all(|f| dir.join(f).is_file()) {
        return false;
    }
    if dir.join("model.safetensors").is_file() {
        return true;
    }
    let idx = dir.join("model.safetensors.index.json");
    if idx.is_file()
        && let Ok(text) = std::fs::read_to_string(&idx)
        && let Ok(parsed) = serde_json::from_str::<ShardIndex>(&text)
    {
        return parsed
            .weight_map
            .values()
            .all(|shard| dir.join(shard).is_file());
    }
    false
}

/// Resolves `model_id` from local disk / Hugging Face cache, or downloads missing files with
/// resumable HTTP Range requests into `~/.cache/huggingface/hub/models--<org>--<repo>/local`.
///
/// # Errors
/// Returns [`EngineError::Hub`] on network or filesystem failure.
pub async fn ensure_model(model_id: &str, show_progress: bool) -> Result<PathBuf, EngineError> {
    if let Some(dir) = find_local_snapshot(model_id) {
        return Ok(dir);
    }

    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_owned());
    let endpoint = endpoint.trim_end_matches('/');

    let target_dir = hf_hub_cache_dir()
        .join(format!("models--{}", model_id.replace('/', "--")))
        .join("local");
    std::fs::create_dir_all(target_dir.join("alignment_tokenizer"))?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .user_agent("cohere-transcribe-rs/0.1")
        .build()
        .map_err(|e| EngineError::Hub(format!("failed to build HTTP client: {e}")))?;

    let token = std::env::var("HF_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty());

    for rel in BASE_FILES {
        let dest = target_dir.join(rel);
        if !dest.is_file() {
            download_file(
                &client,
                endpoint,
                model_id,
                rel,
                &dest,
                token.as_deref(),
                show_progress,
            )
            .await?;
        }
    }

    // Check single-file model.safetensors first; fall back to sharded model.safetensors.index.json.
    let single_dest = target_dir.join("model.safetensors");
    if !single_dest.is_file() {
        let idx_dest = target_dir.join("model.safetensors.index.json");
        let try_single = download_file(
            &client,
            endpoint,
            model_id,
            "model.safetensors",
            &single_dest,
            token.as_deref(),
            show_progress,
        )
        .await;

        if try_single.is_err() {
            download_file(
                &client,
                endpoint,
                model_id,
                "model.safetensors.index.json",
                &idx_dest,
                token.as_deref(),
                show_progress,
            )
            .await?;
            let text = std::fs::read_to_string(&idx_dest)?;
            let parsed: ShardIndex = serde_json::from_str(&text)
                .map_err(|e| EngineError::Hub(format!("invalid shard index: {e}")))?;
            let shards: BTreeSet<String> = parsed.weight_map.into_values().collect();
            for shard in shards {
                let sdest = target_dir.join(&shard);
                if !sdest.is_file() {
                    download_file(
                        &client,
                        endpoint,
                        model_id,
                        &shard,
                        &sdest,
                        token.as_deref(),
                        show_progress,
                    )
                    .await?;
                }
            }
        }
    }

    Ok(target_dir)
}

async fn download_file(
    client: &reqwest::Client,
    endpoint: &str,
    model_id: &str,
    rel_path: &str,
    dest: &Path,
    token: Option<&str>,
    show_progress: bool,
) -> Result<(), EngineError> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    let existing = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);

    let url = format!("{endpoint}/{model_id}/resolve/main/{rel_path}");
    let mut req = client.get(&url);
    if let Some(tok) = token {
        req = req.bearer_auth(tok);
    }
    if existing > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }

    let resp = req
        .send()
        .await
        .map_err(|e| EngineError::Hub(format!("GET {url} failed: {e}")))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(EngineError::Hub(format!(
            "GET {url} returned HTTP {status}"
        )));
    }

    let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
    let content_len = resp.content_length().unwrap_or(0);
    let total = if resumed {
        existing + content_len
    } else {
        content_len
    };

    let pb = if show_progress && total > 1_000_000 {
        let bar = ProgressBar::new(total);
        if let Ok(style) = ProgressStyle::default_bar()
            .template("{msg} [{bar:32.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, {eta})")
        {
            bar.set_style(style);
        }
        bar.set_message(rel_path.to_owned());
        if resumed {
            bar.set_position(existing);
        }
        Some(bar)
    } else {
        None
    };

    let mut file = if resumed {
        std::fs::OpenOptions::new().append(true).open(&part)?
    } else {
        std::fs::File::create(&part)?
    };

    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| EngineError::Hub(format!("stream error for {url}: {e}")))?;
        file.write_all(&bytes)?;
        if let Some(ref bar) = pb {
            bar.inc(bytes.len() as u64);
        }
    }
    file.flush()?;
    drop(file);
    if let Some(bar) = pb {
        bar.finish_and_clear();
    }
    std::fs::rename(&part, dest)?;
    Ok(())
}
