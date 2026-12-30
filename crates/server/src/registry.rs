//! Local runtime endpoint registry (`clade:DES-417`, `clade:RFC-109`).
//!
//! Atomically writes `<endpoints_dir>/tensa-<pid>.json` once the server binds its TCP listener,
//! and removes the file on graceful shutdown so local desktop apps (such as Sona or Chime) can
//! discover all capabilities served by the unified `tensa` daemon without duplicating model
//! weights in unified memory.

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tokio::fs;
use tracing::warn;

const DEFAULT_MANAGED_BY: &str = "external";

/// JSON record written into the shared local runtime endpoint directory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EndpointRecord {
    /// Protocol schema version (`1`).
    pub schema_version: u32,
    /// Service identifier (`"tensa"`).
    pub service: String,
    /// OS process ID.
    pub pid: u32,
    /// Reachable loopback base URL (e.g. `http://127.0.0.1:8420`).
    pub url: String,
    /// Summary of loaded/registered models.
    pub model: String,
    /// Runtime variant / hardware tag.
    pub variant: String,
    /// Advertised endpoint capabilities (e.g. `chat`, `tts`, `asr`, `music`, `video`, `svg`).
    pub capabilities: Vec<String>,
    /// Owner tag (`"external"` for user-launched).
    pub managed_by: String,
    /// Unix epoch seconds when the server became ready.
    pub started_at_unix_s: u64,
    /// Optional Unix Domain Socket path for zero-port local IPC (`clade:RFC-169`,
    /// `clade:DES-577`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uds_path: Option<String>,
}

/// RAII guard that removes the registered endpoint JSON file on shutdown.
#[derive(Debug)]
pub struct EndpointRegistryGuard {
    path: PathBuf,
}

impl EndpointRegistryGuard {
    /// Resolves the shared endpoints directory (`LOCAL_AI_ENDPOINTS_DIR` override or macOS
    /// `~/Library/Application Support/local-ai/endpoints`).
    #[must_use]
    pub fn default_dir() -> PathBuf {
        if let Ok(override_dir) = std::env::var("LOCAL_AI_ENDPOINTS_DIR") {
            let trimmed = override_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("local-ai")
            .join("endpoints")
    }

    /// Resolves the default Unix Domain Socket path for local CLI/daemon reuse
    /// (`$TENSA_RUNTIME_DIR/daemon.sock` or `$HOME/.tensa/daemon.sock`, `clade:DES-577`).
    #[must_use]
    pub fn default_uds_path() -> PathBuf {
        if let Ok(override_dir) = std::env::var(tensa_core::RUNTIME_DIR_ENV) {
            let trimmed = override_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("daemon.sock");
            }
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
        PathBuf::from(home).join(".tensa").join("daemon.sock")
    }

    /// Atomically registers `bound_addr` in [`Self::default_dir`].
    pub async fn register(
        service: &str,
        bound_addr: SocketAddr,
        model: &str,
        variant: &str,
        capabilities: Vec<String>,
    ) -> Option<Self> {
        Self::register_with_uds(
            &Self::default_dir(),
            service,
            bound_addr,
            None,
            model,
            variant,
            capabilities,
        )
        .await
    }

    /// Atomically registers `bound_addr` (and an optional UDS path) inside an explicit directory.
    pub async fn register_in(
        dir: &Path,
        service: &str,
        bound_addr: SocketAddr,
        model: &str,
        variant: &str,
        capabilities: Vec<String>,
    ) -> Option<Self> {
        Self::register_with_uds(dir, service, bound_addr, None, model, variant, capabilities).await
    }

    /// Atomically registers `bound_addr` and optional `uds_path` inside `dir`.
    pub async fn register_with_uds(
        dir: &Path,
        service: &str,
        bound_addr: SocketAddr,
        uds_path: Option<&Path>,
        model: &str,
        variant: &str,
        capabilities: Vec<String>,
    ) -> Option<Self> {
        if let Err(err) = fs::create_dir_all(dir).await {
            warn!(dir = %dir.display(), error = %err, "failed to create endpoints registry dir");
            return None;
        }
        let pid = std::process::id();
        let host = if bound_addr.ip().is_unspecified() {
            "127.0.0.1".to_owned()
        } else {
            bound_addr.ip().to_string()
        };
        let url = format!("http://{host}:{}", bound_addr.port());
        let managed_by = std::env::var("LOCAL_AI_MANAGED_BY")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_MANAGED_BY.to_owned());
        let started_at_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());

        let record = EndpointRecord {
            schema_version: 1,
            service: service.to_owned(),
            pid,
            url,
            model: model.to_owned(),
            variant: variant.to_owned(),
            capabilities,
            managed_by,
            started_at_unix_s,
            uds_path: uds_path.map(|p| p.display().to_string()),
        };
        let payload = match serde_json::to_vec_pretty(&record) {
            Ok(bytes) => bytes,
            Err(err) => {
                warn!(error = %err, "failed to serialize endpoint record");
                return None;
            }
        };
        let final_path = dir.join(format!("{service}-{pid}.json"));
        let tmp_path = dir.join(format!(".{service}-{pid}.json.tmp"));
        if let Err(err) = fs::write(&tmp_path, &payload).await {
            warn!(path = %tmp_path.display(), error = %err, "failed to write temp endpoint file");
            return None;
        }
        if let Err(err) = fs::rename(&tmp_path, &final_path).await {
            warn!(path = %final_path.display(), error = %err, "failed to rename endpoint file");
            let _ = fs::remove_file(&tmp_path).await;
            return None;
        }
        Some(Self { path: final_path })
    }
}

impl Drop for EndpointRegistryGuard {
    #[allow(clippy::disallowed_methods)]
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Scans `dir` for registered `<service>-<pid>.json` endpoint records (excluding the current
/// process), returning `(record_path, record)` pairs sorted by start timestamp descending.
///
/// Callers should probe each record's `url` (`/health` or `/v1/runtime/status`) to distinguish
/// live daemons from stale files left behind by a `SIGKILL`.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn discover_endpoints_in(dir: &Path, service: &str) -> Vec<(PathBuf, EndpointRecord)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let my_pid = std::process::id();
    let prefix = format!("{service}-");
    let mut found = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with(&prefix) || !name.ends_with(".json") {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(record) = serde_json::from_slice::<EndpointRecord>(&bytes) else {
            continue;
        };
        if record.service != service || record.pid == my_pid {
            continue;
        }
        found.push((path, record));
    }

    found.sort_by_key(|a| std::cmp::Reverse(a.1.started_at_unix_s));
    found
}
