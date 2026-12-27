//! Hugging Face Hub cache resolution and resumable downloader for
//! `CohereLabs/cohere-transcribe-2.0-nano` and `CohereLabs/cohere-transcribe-2.0`
//! (`clade:RFC-159`).
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::path::{Path, PathBuf};

use tensa_hub::{
    HubOptions, default_hf_cache_dir, download_sharded_model_files,
    find_cached_snapshot_with_legacy, has_complete_weights, is_complete_exact_files,
    validate_repo_id,
};

use crate::engine::EngineError;

const BASE_FILES: [&str; 4] = [
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "alignment_tokenizer/tokenizer.json",
];

/// Returns the standard Hugging Face Hub cache directory (`HF_HUB_CACHE` / `HF_HOME/hub` or
/// `~/.cache/huggingface/hub`).
#[must_use]
pub fn hf_hub_cache_dir() -> PathBuf {
    default_hf_cache_dir()
}

/// Attempts to locate an already-cached local snapshot for `model_id` without network access.
///
/// Preserves read-only compatibility with legacy `models--<org>--<repo>/local` caches while
/// preferring standard `snapshots/<sha>` layouts.
#[must_use]
pub fn find_local_snapshot(model_id: &str) -> Option<PathBuf> {
    find_local_snapshot_in(model_id, &hf_hub_cache_dir())
}

#[must_use]
fn find_local_snapshot_in(model_id: &str, cache_dir: &Path) -> Option<PathBuf> {
    let as_path = Path::new(model_id);
    if as_path.is_dir() && is_complete_snapshot(as_path) {
        return Some(as_path.to_path_buf());
    }
    find_cached_snapshot_with_legacy(
        cache_dir,
        model_id,
        "main",
        &["local"],
        is_complete_snapshot,
    )
}

fn is_complete_snapshot(dir: &Path) -> bool {
    is_complete_exact_files(dir, &BASE_FILES) && has_complete_weights(dir)
}

/// Resolves `model_id` from local disk / Hugging Face cache, or downloads missing files into the
/// unified Hugging Face cache (`snapshots/<sha>/`) via `tensa-hub`.
///
/// # Errors
/// Returns [`EngineError::Hub`] on invalid repo IDs, malformed indexes, or network/filesystem
/// failures.
pub async fn ensure_model(model_id: &str, show_progress: bool) -> Result<PathBuf, EngineError> {
    let mut opts = HubOptions::from_env(None, false);
    opts.show_progress = show_progress;
    opts.user_agent = format!("cohere-transcribe-rs/{}", env!("CARGO_PKG_VERSION"));
    ensure_model_with_options(model_id, &opts).await
}

/// Same as [`ensure_model`], using explicit [`HubOptions`] (for tests or custom cache / endpoint
/// overrides).
///
/// # Errors
/// Returns [`EngineError::Hub`] on validation, network, or filesystem failures.
pub async fn ensure_model_with_options(
    model_id: &str,
    opts: &HubOptions,
) -> Result<PathBuf, EngineError> {
    let cache_dir = opts.resolved_cache_dir();
    if let Some(dir) = find_local_snapshot_in(model_id, &cache_dir) {
        return Ok(dir);
    }

    validate_repo_id(model_id).map_err(|e| EngineError::Hub(e.to_string()))?;

    let downloaded = download_sharded_model_files(model_id, &BASE_FILES, opts)
        .await
        .map_err(|e| EngineError::Hub(e.to_string()))?;
    Ok(downloaded.model_dir)
}

#[cfg(test)]
mod tests {
    use std::{
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use axum::{Router, extract::Path as AxumPath, http::StatusCode, routing::get};
    use tensa_hub::HubOptions;
    use tokio::net::TcpListener;

    use super::{ensure_model_with_options, find_local_snapshot_in, is_complete_snapshot};

    fn write_base_files(dir: &Path) {
        std::fs::create_dir_all(dir.join("alignment_tokenizer")).unwrap();
        for rel in [
            "config.json",
            "processor_config.json",
            "tokenizer.json",
            "alignment_tokenizer/tokenizer.json",
        ] {
            std::fs::write(dir.join(rel), b"{}").unwrap();
        }
    }

    #[test]
    fn test_should_treat_traversal_and_empty_index_snapshots_as_incomplete() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("outside.safetensors"), b"DATA").unwrap();

        let snap = tmp.path().join("snap");
        write_base_files(&snap);
        std::fs::write(
            snap.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"../outside.safetensors"}}"#,
        )
        .unwrap();
        assert!(!is_complete_snapshot(&snap));

        std::fs::write(
            snap.join("model.safetensors.index.json"),
            r#"{"weight_map":{}}"#,
        )
        .unwrap();
        assert!(!is_complete_snapshot(&snap));
    }

    #[test]
    fn test_should_find_legacy_local_cache_read_only() {
        let tmp = tempfile::tempdir().unwrap();
        let legacy = tmp.path().join("models--org--cohere").join("local");
        write_base_files(&legacy);
        std::fs::write(legacy.join("model.safetensors"), b"ST").unwrap();

        let found = find_local_snapshot_in("org/cohere", tmp.path());
        assert_eq!(found, Some(legacy));
    }

    #[tokio::test]
    async fn test_should_reject_traversal_shard_index_without_writing_or_fetching_shard() {
        let shard_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&shard_hits);

        let app = Router::new()
            .route(
                "/evil/asr/resolve/{rev}/config.json",
                get(|| async { "{}" }),
            )
            .route(
                "/evil/asr/resolve/{rev}/processor_config.json",
                get(|| async { "{}" }),
            )
            .route(
                "/evil/asr/resolve/{rev}/tokenizer.json",
                get(|| async { "{}" }),
            )
            .route(
                "/evil/asr/resolve/{rev}/alignment_tokenizer/tokenizer.json",
                get(|| async { "{}" }),
            )
            .route(
                "/evil/asr/resolve/{rev}/model.safetensors",
                get(|| async { (StatusCode::NOT_FOUND, "sharded") }),
            )
            .route(
                "/evil/asr/resolve/{rev}/model.safetensors.index.json",
                get(|| async { r#"{"weight_map":{"w":"../escaped.safetensors"}}"# }),
            )
            .route(
                "/evil/asr/resolve/{rev}/{*rest}",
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
        let mut opts = HubOptions::from_env(Some(format!("http://{addr}")), false);
        opts.cache_dir = Some(cache_root.clone());
        opts.show_progress = false;

        let err = ensure_model_with_options("evil/asr", &opts)
            .await
            .expect_err("traversal shard index must be rejected");
        assert!(
            err.to_string().contains("must be a plain file name"),
            "unexpected error: {err}"
        );
        assert_eq!(shard_hits.load(Ordering::SeqCst), 0);
        assert!(
            !cache_root
                .join("models--evil--asr")
                .join("snapshots")
                .join("escaped.safetensors")
                .exists()
        );

        server.abort();
    }
}
