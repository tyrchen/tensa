//! Embeddable Tensa Studio web UI asset router and Phase 4 closed-loop Flywheel, Multi-Model
//! Eval Diff / Arena, and Real-Time Hardware Telemetry control plane (`clade:DES-566`).
//!
//! # Resolution Precedence
//!
//! [`router`] resolves static Studio assets in the following order:
//! 1. Caller-supplied `override_dir` (if `override_dir/index.html` exists on disk).
//! 2. Compile-time embedded bundle (`web-dist/` for published packages or `apps/studio/dist/` in
//!    workspace builds) via [`embedded_router`].
//! 3. Local workspace development build at `apps/studio/dist/index.html` relative to CWD.
//!
//! Whenever static assets are present, [`router`] and [`embedded_router`] automatically merge
//! [`api_router`] so all `/v1/studio/*` endpoints are live in `tensa serve`. Headless hosts and
//! integration tests can also mount [`api_router`] or [`api_router_with_db`] directly.
#![forbid(unsafe_code)]

pub mod arena;
pub mod error;
pub mod flywheel;
pub mod store;
pub mod telemetry;

use std::path::{Component, Path, PathBuf};

use axum::{
    Router,
    routing::{get, patch, post},
};
#[cfg(not(any(tensa_embedded_studio_local, tensa_embedded_studio)))]
use mime_guess as _;
#[cfg(not(any(tensa_embedded_studio_local, tensa_embedded_studio)))]
use rust_embed as _;
use tower_http::services::{ServeDir, ServeFile};

use crate::store::StudioStore;

/// Maximum accepted relative asset path length in bytes.
const MAX_ASSET_PATH_BYTES: usize = 256;

/// Builds the Studio Phase 4 HTTP/SSE API router backed by the default SQLite database
/// (`~/.tensa/studio_phase4.sqlite3`).
pub fn api_router() -> Router {
    api_router_with_store(StudioStore::default_store())
}

/// Builds the Studio Phase 4 HTTP/SSE API router backed by a custom SQLite file path.
pub fn api_router_with_db(db_path: PathBuf) -> Router {
    api_router_with_store(StudioStore::new(db_path))
}

/// Builds the Studio Phase 4 HTTP/SSE API router with an explicit [`StudioStore`].
pub fn api_router_with_store(store: StudioStore) -> Router {
    Router::new()
        // Serve-to-Train Closed-Loop Flywheel Pipeline
        .route(
            "/v1/studio/flywheel/samples",
            post(flywheel::post_sample).get(flywheel::list_samples),
        )
        .route(
            "/v1/studio/flywheel/samples/{id}",
            patch(flywheel::patch_sample).delete(flywheel::delete_sample),
        )
        .route(
            "/v1/studio/flywheel/snapshots",
            post(flywheel::post_snapshot).get(flywheel::list_snapshots),
        )
        .route("/v1/studio/flywheel/launch", post(flywheel::post_launch))
        .route("/v1/studio/flywheel/lineage", get(flywheel::get_lineage))
        .route(
            "/v1/studio/flywheel/artifacts/{id}/eval-gate",
            post(flywheel::post_bind_eval_gate),
        )
        .route(
            "/v1/studio/flywheel/artifacts/{id}/promote",
            post(flywheel::post_promote_artifact),
        )
        .route(
            "/v1/studio/flywheel/artifacts/{id}/rollback",
            post(flywheel::post_rollback_artifact),
        )
        // Multi-Model Eval Diff & Side-by-Side Arena Workbench
        .route(
            "/v1/studio/arena/runs",
            post(arena::post_arena_run).get(arena::list_arena_runs),
        )
        .route("/v1/studio/arena/runs/{id}", get(arena::get_arena_run))
        .route(
            "/v1/studio/arena/runs/{id}/vote",
            post(arena::post_arena_vote),
        )
        .route(
            "/v1/studio/arena/runs/{id}/export-dpo",
            post(arena::post_export_arena_dpo),
        )
        // Real-Time GPU & Training Hardware Bottleneck Telemetry
        .route(
            "/v1/studio/telemetry/runs",
            get(telemetry::list_telemetry_runs),
        )
        .route(
            "/v1/studio/telemetry/runs/{run_id}",
            get(telemetry::get_telemetry_run),
        )
        .route(
            "/v1/studio/telemetry/runs/{run_id}/points",
            post(telemetry::post_telemetry_points),
        )
        .route(
            "/v1/studio/telemetry/runs/{run_id}/stream",
            get(telemetry::stream_telemetry_run),
        )
        .with_state(store)
}

/// Strict relative-path validator blocking traversal (`..`), NUL, backslashes, and
/// percent-encoded escapes before serving embedded assets (which read from disk in debug
/// builds).
#[must_use]
pub fn is_safe_asset_path(path: &str) -> bool {
    if path.is_empty()
        || path.len() > MAX_ASSET_PATH_BYTES
        || path.contains('\0')
        || path.contains('\\')
        || path.contains('%')
        || path.starts_with('/')
    {
        return false;
    }
    Path::new(path)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
}

// `rust_embed`'s debug-mode `impl RustEmbed` calls `std::fs::symlink_metadata`;
// release builds embed all bytes directly into the binary with zero filesystem I/O.
#[cfg(any(tensa_embedded_studio_local, tensa_embedded_studio))]
#[allow(clippy::disallowed_methods)]
mod embedded {
    use axum::{
        Router,
        body::Body,
        http::{HeaderValue, StatusCode, Uri, header},
        response::{IntoResponse, Response},
        routing::get,
    };
    use rust_embed::Embed;

    use super::{api_router, is_safe_asset_path};

    #[cfg(tensa_embedded_studio_local)]
    #[derive(Embed)]
    #[folder = "web-dist"]
    struct StudioAssets;

    #[cfg(all(not(tensa_embedded_studio_local), tensa_embedded_studio))]
    #[derive(Embed)]
    #[folder = "../../apps/studio/dist"]
    struct StudioAssets;

    /// Returns an Axum fallback [`Router`] serving the compile-time embedded Studio bundle
    /// merged with the Phase 4 Studio API router.
    pub fn router() -> Option<Router> {
        StudioAssets::get("index.html")?;
        Some(api_router().fallback(get(serve_embedded)))
    }

    async fn serve_embedded(uri: Uri) -> Response {
        let trimmed = uri.path().trim_start_matches('/');
        let path = if trimmed.is_empty() {
            "index.html"
        } else {
            trimmed
        };
        if !is_safe_asset_path(path) {
            return StatusCode::BAD_REQUEST.into_response();
        }

        if let Some(asset) = StudioAssets::get(path) {
            return asset_response(path, asset.data.into_owned());
        }

        // SPA fallback for client-side routes; never return HTML for missing hashed assets.
        if !path.starts_with("assets/")
            && let Some(index) = StudioAssets::get("index.html")
        {
            return asset_response("index.html", index.data.into_owned());
        }

        StatusCode::NOT_FOUND.into_response()
    }

    fn asset_response(path: &str, bytes: Vec<u8>) -> Response {
        let mime = mime_guess::from_path(path).first_or_octet_stream();
        let cache = if path.starts_with("assets/") {
            "public, max-age=31536000, immutable"
        } else {
            "no-cache"
        };
        let mut resp = Response::new(Body::from(bytes));
        if let Ok(ct) = HeaderValue::from_str(mime.as_ref()) {
            resp.headers_mut().insert(header::CONTENT_TYPE, ct);
        }
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
        resp
    }
}

/// Builds the compile-time embedded Tensa Studio fallback router when built assets were bundled.
#[must_use]
pub fn embedded_router() -> Option<Router> {
    #[cfg(any(tensa_embedded_studio_local, tensa_embedded_studio))]
    {
        embedded::router()
    }
    #[cfg(not(any(tensa_embedded_studio_local, tensa_embedded_studio)))]
    {
        None
    }
}

/// Resolves a Tensa Studio fallback [`Router`] from an optional disk override, the compile-time
/// embedded bundle, or a local workspace `apps/studio/dist` build, automatically merged with
/// [`api_router`].
///
/// Pass the returned router directly to `TensaHost::builder().optional_fallback(...)`.
pub async fn router(override_dir: Option<&Path>) -> Option<Router> {
    if let Some(dir) = override_dir {
        if tokio::fs::try_exists(dir.join("index.html"))
            .await
            .unwrap_or(false)
        {
            tracing::info!(dir = %dir.display(), "serving Tensa Studio UI from disk");
            let index = dir.join("index.html");
            return Some(
                api_router().fallback_service(ServeDir::new(dir).fallback(ServeFile::new(index))),
            );
        }
        return embedded_router();
    }

    if let Some(embedded) = embedded_router() {
        tracing::info!("serving embedded Tensa Studio UI");
        return Some(embedded);
    }

    let local_dist = PathBuf::from("apps/studio/dist");
    if tokio::fs::try_exists(local_dist.join("index.html"))
        .await
        .unwrap_or(false)
    {
        tracing::info!("serving Tensa Studio UI from apps/studio/dist");
        let index = local_dist.join("index.html");
        return Some(
            api_router()
                .fallback_service(ServeDir::new(local_dist).fallback(ServeFile::new(index))),
        );
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_validate_safe_asset_paths_strictly() {
        assert!(is_safe_asset_path("index.html"));
        assert!(is_safe_asset_path("assets/index-abc123.js"));
        assert!(is_safe_asset_path("favicon.svg"));

        assert!(!is_safe_asset_path(""));
        assert!(!is_safe_asset_path("/index.html"));
        assert!(!is_safe_asset_path("../secret"));
        assert!(!is_safe_asset_path("assets/../../etc/passwd"));
        assert!(!is_safe_asset_path("assets\\index.js"));
        assert!(!is_safe_asset_path("assets/%2e%2e/secret"));
        assert!(!is_safe_asset_path("index.html\0.png"));
        assert!(!is_safe_asset_path(&"a".repeat(MAX_ASSET_PATH_BYTES + 1)));
    }

    #[tokio::test]
    async fn test_should_resolve_override_directory_when_index_present() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = router(Some(dir.path())).await;
        assert_eq!(missing.is_some(), embedded_router().is_some());

        tokio::fs::write(
            dir.path().join("index.html"),
            "<!doctype html><html></html>",
        )
        .await
        .expect("write index.html");
        let found = router(Some(dir.path())).await;
        assert!(found.is_some());
    }
}
