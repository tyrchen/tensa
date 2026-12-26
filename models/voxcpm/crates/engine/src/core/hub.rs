//! Model resolution for local directories and HuggingFace Hub repositories.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use hf_hub::HFClientSync;
use serde::Deserialize;
use tracing::info;

use crate::core::error::{Result, VoxCpmError};

/// Default recommended VoxCPM2 MLX checkpoint (8-bit LM, full-precision DiT & AudioVAE V2).
pub const DEFAULT_MODEL_REPO: &str = "mlx-community/VoxCPM2-8bit";

/// Resolved file paths required to load a VoxCPM2 MLX model.
#[derive(Debug, Clone)]
pub struct ResolvedModelFiles {
    /// Model directory (local folder or HF cache snapshot directory).
    pub model_dir: PathBuf,
    /// Path to `config.json`.
    pub config_path: PathBuf,
    /// Path to `tokenizer.json`.
    pub tokenizer_path: PathBuf,
    /// One or more `.safetensors` weight files (single or sharded).
    pub weight_files: Vec<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: std::collections::HashMap<String, String>,
}

/// Expand user-friendly precision shorthands (`"8bit"`, `"4bit"`, `"bf16"`) to their
/// corresponding `mlx-community/VoxCPM2-*` HuggingFace repository IDs.
///
/// Any other value (full repo ID or local filesystem path) is returned unchanged.
#[must_use]
pub fn expand_model_shorthand(spec: &str) -> String {
    match spec.trim() {
        "8bit" | "8-bit" => "mlx-community/VoxCPM2-8bit".to_string(),
        "4bit" | "4-bit" => "mlx-community/VoxCPM2-4bit".to_string(),
        "bf16" | "full" => "mlx-community/VoxCPM2-bf16".to_string(),
        other => other.to_string(),
    }
}

/// Resolve a model specification (local directory path, precision shorthand such as
/// `"8bit"` / `"4bit"` / `"bf16"`, or HuggingFace repo ID such as
/// `"mlx-community/VoxCPM2-8bit"`) to local cached file paths.
///
/// Runs synchronously during model startup or on the dedicated Metal worker thread.
#[allow(clippy::disallowed_methods)]
pub fn resolve_model_files(model_spec: &str) -> Result<ResolvedModelFiles> {
    let expanded = expand_model_shorthand(model_spec);
    let model_spec = expanded.as_str();
    let candidate = Path::new(model_spec);
    if candidate.is_dir() {
        return resolve_local_dir(candidate);
    }

    let (owner, name) = parse_repo_id(model_spec)?;
    info!(
        repo = model_spec,
        "resolving model files from HuggingFace Hub"
    );

    let client = HFClientSync::new()
        .map_err(|e| VoxCpmError::Hub(format!("failed to initialize HF Hub client: {e}")))?;
    let repo = client.model(owner, name);

    let config_path = repo
        .download_file()
        .filename("config.json")
        .send()
        .map_err(|e| VoxCpmError::Hub(format!("failed to download config.json: {e}")))?;

    let tokenizer_path = repo
        .download_file()
        .filename("tokenizer.json")
        .send()
        .map_err(|e| VoxCpmError::Hub(format!("failed to download tokenizer.json: {e}")))?;

    // Try single `model.safetensors` first; fall back to sharded `model.safetensors.index.json`.
    let weight_files = match repo.download_file().filename("model.safetensors").send() {
        Ok(single) => vec![single],
        Err(_) => {
            let index_path = repo
                .download_file()
                .filename("model.safetensors.index.json")
                .send()
                .map_err(|e| {
                    VoxCpmError::Hub(format!(
                        "failed to download model.safetensors or model.safetensors.index.json: {e}"
                    ))
                })?;
            let index_raw = std::fs::read_to_string(&index_path)
                .map_err(|e| VoxCpmError::io_path(&index_path, e))?;
            let index: SafetensorsIndex = serde_json::from_str(&index_raw)
                .map_err(|e| VoxCpmError::Config(format!("invalid safetensors index: {e}")))?;
            let unique_shards: BTreeSet<String> = index.weight_map.into_values().collect();
            let mut paths = Vec::with_capacity(unique_shards.len());
            for shard in unique_shards {
                let p = repo
                    .download_file()
                    .filename(shard.clone())
                    .send()
                    .map_err(|e| {
                        VoxCpmError::Hub(format!("failed to download shard {shard}: {e}"))
                    })?;
                paths.push(p);
            }
            paths
        }
    };

    let model_dir = config_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    Ok(ResolvedModelFiles {
        model_dir,
        config_path,
        tokenizer_path,
        weight_files,
    })
}

#[allow(clippy::disallowed_methods)]
fn resolve_local_dir(dir: &Path) -> Result<ResolvedModelFiles> {
    let config_path = dir.join("config.json");
    let tokenizer_path = dir.join("tokenizer.json");
    if !config_path.is_file() {
        return Err(VoxCpmError::Config(format!(
            "missing config.json in {}",
            dir.display()
        )));
    }
    if !tokenizer_path.is_file() {
        return Err(VoxCpmError::Tokenizer(format!(
            "missing tokenizer.json in {}",
            dir.display()
        )));
    }

    let single = dir.join("model.safetensors");
    let index_path = dir.join("model.safetensors.index.json");
    let weight_files = if single.is_file() {
        vec![single]
    } else if index_path.is_file() {
        let index_raw = std::fs::read_to_string(&index_path)
            .map_err(|e| VoxCpmError::io_path(&index_path, e))?;
        let index: SafetensorsIndex = serde_json::from_str(&index_raw)
            .map_err(|e| VoxCpmError::Config(format!("invalid safetensors index: {e}")))?;
        let unique_shards: BTreeSet<String> = index.weight_map.into_values().collect();
        let mut paths = Vec::with_capacity(unique_shards.len());
        for shard in unique_shards {
            let p = dir.join(&shard);
            if !p.is_file() {
                return Err(VoxCpmError::Config(format!(
                    "missing shard file {}",
                    p.display()
                )));
            }
            paths.push(p);
        }
        paths
    } else {
        return Err(VoxCpmError::Config(format!(
            "no model.safetensors or model.safetensors.index.json found in {}",
            dir.display()
        )));
    };

    Ok(ResolvedModelFiles {
        model_dir: dir.to_path_buf(),
        config_path,
        tokenizer_path,
        weight_files,
    })
}

fn parse_repo_id(spec: &str) -> Result<(&str, &str)> {
    let mut parts = spec.split('/');
    let owner = parts.next().filter(|s| !s.is_empty());
    let name = parts.next().filter(|s| !s.is_empty());
    if parts.next().is_some() {
        return Err(VoxCpmError::InvalidInput(format!(
            "invalid model repo ID '{spec}': expected 'owner/name' or local directory path"
        )));
    }
    match (owner, name) {
        (Some(o), Some(n)) => Ok((o, n)),
        _ => Err(VoxCpmError::InvalidInput(format!(
            "model path '{spec}' does not exist locally and is not a valid 'owner/name' \
             HuggingFace repo ID"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::parse_repo_id;

    #[test]
    fn test_should_parse_valid_repo_id() {
        assert_eq!(
            parse_repo_id("mlx-community/VoxCPM2-8bit").expect("valid repo"),
            ("mlx-community", "VoxCPM2-8bit")
        );
        assert!(parse_repo_id("invalid-repo").is_err());
        assert!(parse_repo_id("a/b/c").is_err());
    }
}
