//! Model resolution for local directories and HuggingFace Hub repositories (`clade:RFC-159`).

use std::path::{Path, PathBuf};

use tensa_core::{CheckpointRoot, FileName, ShardIndex};
use tensa_hub::{
    HubOptions, download_sharded_model_files_blocking, find_cached_snapshot, validate_repo_id,
};
use tracing::info;

use crate::core::error::{Result, VoxCpmError};

/// Default recommended VoxCPM2 MLX checkpoint (8-bit LM, full-precision DiT & AudioVAE V2).
pub const DEFAULT_MODEL_REPO: &str = "mlx-community/VoxCPM2-8bit";

const REQUIRED_BASE_FILES: [&str; 2] = ["config.json", "tokenizer.json"];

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
    let opts = HubOptions::from_env(None, false);
    resolve_model_files_with_options(model_spec, &opts)
}

/// Same as [`resolve_model_files`], using explicit [`HubOptions`] (for tests or custom cache /
/// endpoint overrides).
#[allow(clippy::disallowed_methods)]
pub fn resolve_model_files_with_options(
    model_spec: &str,
    opts: &HubOptions,
) -> Result<ResolvedModelFiles> {
    let expanded = expand_model_shorthand(model_spec);
    let model_spec = expanded.as_str();
    let candidate = Path::new(model_spec);
    if candidate.is_dir() {
        return resolve_local_dir(candidate);
    }

    validate_repo_id(model_spec).map_err(|_| {
        VoxCpmError::InvalidInput(format!(
            "model path '{model_spec}' does not exist locally and is not a valid 'owner/name' \
             HuggingFace repo ID"
        ))
    })?;

    let cache_dir = opts.resolved_cache_dir();
    if !opts.check_updates
        && let Some(cached_dir) =
            find_cached_snapshot(&cache_dir, model_spec, &opts.revision, |dir| {
                resolve_local_dir(dir).is_ok()
            })
    {
        return resolve_local_dir(&cached_dir);
    }

    info!(
        repo = model_spec,
        "resolving model files from HuggingFace Hub"
    );

    let downloaded = download_sharded_model_files_blocking(model_spec, &REQUIRED_BASE_FILES, opts)
        .map_err(|e| VoxCpmError::Hub(format!("failed to download model {model_spec}: {e}")))?;

    resolve_local_dir(&downloaded.model_dir)
}

#[allow(clippy::disallowed_methods)]
fn resolve_local_dir(dir: &Path) -> Result<ResolvedModelFiles> {
    let root = CheckpointRoot::open(dir).map_err(|e| VoxCpmError::Config(e.to_string()))?;

    let config_name =
        FileName::parse("config.json").map_err(|e| VoxCpmError::Config(e.to_string()))?;
    let config_path = root
        .resolve_optional_file(&config_name)
        .map_err(|e| VoxCpmError::Config(e.to_string()))?
        .filter(|p| p.is_file())
        .ok_or_else(|| VoxCpmError::Config(format!("missing config.json in {}", dir.display())))?;

    let tok_name =
        FileName::parse("tokenizer.json").map_err(|e| VoxCpmError::Tokenizer(e.to_string()))?;
    let tokenizer_path = root
        .resolve_optional_file(&tok_name)
        .map_err(|e| VoxCpmError::Tokenizer(e.to_string()))?
        .filter(|p| p.is_file())
        .ok_or_else(|| {
            VoxCpmError::Tokenizer(format!("missing tokenizer.json in {}", dir.display()))
        })?;

    let single_name = FileName::parse(ShardIndex::SINGLE_FILE_NAME)
        .map_err(|e| VoxCpmError::Config(e.to_string()))?;
    let single_opt = root
        .resolve_optional_file(&single_name)
        .map_err(|e| VoxCpmError::Config(e.to_string()))?
        .filter(|p| p.is_file());

    let weight_files = if let Some(single) = single_opt {
        vec![single]
    } else if let Some(index) =
        ShardIndex::load_in(&root).map_err(|e| VoxCpmError::Config(e.to_string()))?
    {
        let unique_shards = index.into_unique_shards();
        let mut paths = Vec::with_capacity(unique_shards.len());
        for shard in unique_shards {
            let resolved = root
                .resolve_optional_file(&shard)
                .map_err(|e| VoxCpmError::Config(e.to_string()))?
                .filter(|p| p.is_file())
                .ok_or_else(|| {
                    VoxCpmError::Config(format!(
                        "missing shard file {}",
                        shard.join_to(dir).display()
                    ))
                })?;
            paths.push(resolved);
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

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use axum::{Router, extract::Path as AxumPath, http::StatusCode, routing::get};
    use tensa_hub::{HubOptions, validate_repo_id};
    use tokio::net::TcpListener;

    use super::resolve_model_files_with_options;

    #[test]
    fn test_should_parse_valid_repo_id() {
        assert_eq!(
            validate_repo_id("mlx-community/VoxCPM2-8bit").expect("valid repo"),
            ("mlx-community", "VoxCPM2-8bit")
        );
        assert!(validate_repo_id("invalid-repo").is_err());
        assert!(validate_repo_id("a/b/c").is_err());
    }

    #[test]
    fn test_should_reject_local_traversal_shard_pointing_to_valid_outside_file() {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("outside.safetensors");
        // Minimal valid safetensors header (`{}`)
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&2_u64.to_le_bytes());
        st_bytes.extend_from_slice(b"{}");
        std::fs::write(&outside, &st_bytes).unwrap();

        let model_dir = tmp.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(model_dir.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(
            model_dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"../outside.safetensors"}}"#,
        )
        .unwrap();

        let opts = HubOptions::from_env(None, true);
        let err = resolve_model_files_with_options(model_dir.to_str().unwrap(), &opts)
            .expect_err("local traversal shard must be rejected");
        assert!(
            err.to_string().contains("must be a plain file name"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_should_reject_remote_traversal_without_touching_outside_file() {
        let shard_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&shard_hits);

        let app = Router::new()
            .route(
                "/evil/voxcpm/resolve/{rev}/config.json",
                get(|| async { "{}" }),
            )
            .route(
                "/evil/voxcpm/resolve/{rev}/tokenizer.json",
                get(|| async { "{}" }),
            )
            .route(
                "/evil/voxcpm/resolve/{rev}/model.safetensors",
                get(|| async { (StatusCode::NOT_FOUND, "sharded") }),
            )
            .route(
                "/evil/voxcpm/resolve/{rev}/model.safetensors.index.json",
                get(|| async { r#"{"weight_map":{"w":"../victim.txt"}}"# }),
            )
            .route(
                "/evil/voxcpm/resolve/{rev}/{*rest}",
                get(move |AxumPath((_rev, _rest)): AxumPath<(String, String)>| {
                    let hits = Arc::clone(&hits_clone);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        "EVIL"
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = tempfile::tempdir().unwrap();
        let cache_root = tmp.path().join("hub");
        let victim = cache_root
            .join("models--evil--voxcpm")
            .join("snapshots")
            .join("victim.txt");
        std::fs::create_dir_all(victim.parent().unwrap()).unwrap();
        std::fs::write(&victim, b"DO_NOT_DELETE").unwrap();

        let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
        opts.cache_dir = Some(cache_root);
        opts.show_progress = false;

        let err = tokio::task::spawn_blocking(move || {
            resolve_model_files_with_options("evil/voxcpm", &opts)
        })
        .await
        .unwrap()
        .expect_err("remote traversal index must fail");
        assert!(
            err.to_string().contains("must be a plain file name"),
            "unexpected error: {err}"
        );
        assert_eq!(shard_hits.load(Ordering::SeqCst), 0);
        assert_eq!(
            std::fs::read(&victim).unwrap(),
            b"DO_NOT_DELETE",
            "existing file outside snapshot dir must remain intact"
        );

        server.abort();
    }
}
