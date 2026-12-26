//! Unified SQLite + filesystem media artifact and history store (`clade:RFC-109`).
//!
//! Stores generated audio, video, SVG, and transcription artifacts under a single managed data
//! directory using UUID filenames to prevent path traversal, indexed in SQLite WAL mode.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    error::{Result, RuntimeError},
    model::ModelCapability,
};

/// Metadata for one persisted media artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactMeta {
    /// Unique artifact identifier (UUID v4).
    pub id: String,
    /// Capability that produced this artifact.
    pub capability: ModelCapability,
    /// Model identifier that produced this artifact.
    pub model_id: String,
    /// MIME type (e.g. `"audio/wav"`, `"video/mp4"`, `"image/svg+xml"`).
    pub mime_type: String,
    /// File extension without leading dot (e.g. `"wav"`, `"mp4"`, `"svg"`).
    pub extension: String,
    /// Byte length on disk.
    pub size_bytes: u64,
    /// Short summary or prompt preview.
    pub title: String,
    /// Optional structured JSON metadata (dimensions, seed, BPM, SVG stats, ASR payload, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    /// Unix creation timestamp in seconds.
    pub created_at_unix_s: u64,
}

/// History item returned by `/v1/history`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryEntry {
    /// Artifact metadata.
    #[serde(flatten)]
    pub artifact: ArtifactMeta,
    /// Relative HTTP download URL (`/v1/artifacts/{id}`).
    pub url: String,
}

/// Managed local artifact & history repository.
#[derive(Debug, Clone)]
pub struct ArtifactStore {
    root_dir: PathBuf,
    conn: Arc<Mutex<Connection>>,
}

impl ArtifactStore {
    /// Opens (or initializes) an artifact store rooted at `root_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::Io`] or [`RuntimeError::Sqlite`] if directory creation or database
    /// initialization fails.
    #[allow(clippy::disallowed_methods)]
    pub fn open(root_dir: impl AsRef<Path>) -> Result<Self> {
        let root_dir = root_dir.as_ref().to_path_buf();
        let blobs_dir = root_dir.join("artifacts");
        std::fs::create_dir_all(&blobs_dir)?;
        let db_path = root_dir.join("tensa.sqlite3");
        let conn = Connection::open(&db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             CREATE TABLE IF NOT EXISTS artifacts (
                 id TEXT PRIMARY KEY,
                 capability TEXT NOT NULL,
                 model_id TEXT NOT NULL,
                 mime_type TEXT NOT NULL,
                 extension TEXT NOT NULL,
                 size_bytes INTEGER NOT NULL,
                 title TEXT NOT NULL,
                 created_at_unix_s INTEGER NOT NULL,
                 metadata_json TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_artifacts_cap_created
                 ON artifacts (capability, created_at_unix_s DESC);",
        )?;
        // Automatic idempotent migration for pre-existing tensa.sqlite3 databases.
        let has_metadata_col = {
            let mut stmt = conn.prepare("PRAGMA table_info(artifacts)")?;
            let cols = stmt
                .query_map([], |row| row.get::<_, String>(1))?
                .filter_map(std::result::Result::ok)
                .collect::<Vec<_>>();
            cols.iter().any(|c| c == "metadata_json")
        };
        if !has_metadata_col {
            conn.execute_batch("ALTER TABLE artifacts ADD COLUMN metadata_json TEXT;")?;
        }
        Ok(Self {
            root_dir,
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Returns the managed data root directory used by this store.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Persists `bytes` as a new managed artifact and records its metadata in SQLite.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::InvalidArgument`] for an invalid extension, or I/O / SQLite errors.
    pub async fn put_bytes(
        &self,
        capability: ModelCapability,
        model_id: &str,
        mime_type: &str,
        extension: &str,
        title: &str,
        bytes: &[u8],
    ) -> Result<ArtifactMeta> {
        self.put_bytes_with_metadata(
            capability, model_id, mime_type, extension, title, bytes, None,
        )
        .await
    }

    /// Persists `bytes` as a new managed artifact with optional structured JSON `metadata`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::InvalidArgument`] for an invalid extension, or I/O / SQLite errors.
    #[allow(clippy::too_many_arguments)]
    pub async fn put_bytes_with_metadata(
        &self,
        capability: ModelCapability,
        model_id: &str,
        mime_type: &str,
        extension: &str,
        title: &str,
        bytes: &[u8],
        metadata: Option<serde_json::Value>,
    ) -> Result<ArtifactMeta> {
        let ext = sanitize_extension(extension)?;
        let id = Uuid::new_v4().to_string();
        let path = self.blob_path(&id, &ext);
        tokio::fs::write(&path, bytes).await?;

        let metadata_json = metadata
            .as_ref()
            .and_then(|v| serde_json::to_string(v).ok());
        let meta = ArtifactMeta {
            id: id.clone(),
            capability,
            model_id: model_id.to_owned(),
            mime_type: mime_type.to_owned(),
            extension: ext,
            size_bytes: bytes.len() as u64,
            title: title.chars().take(240).collect(),
            metadata,
            created_at_unix_s: unix_now_s(),
        };

        let conn = Arc::clone(&self.conn);
        let meta_clone = meta.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            let guard = conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.execute(
                "INSERT INTO artifacts (id, capability, model_id, mime_type, extension, \
                 size_bytes, title, created_at_unix_s, metadata_json) VALUES (?1, ?2, ?3, ?4, ?5, \
                 ?6, ?7, ?8, ?9)",
                params![
                    meta_clone.id,
                    meta_clone.capability.as_str(),
                    meta_clone.model_id,
                    meta_clone.mime_type,
                    meta_clone.extension,
                    i64::try_from(meta_clone.size_bytes).unwrap_or(i64::MAX),
                    meta_clone.title,
                    i64::try_from(meta_clone.created_at_unix_s).unwrap_or(i64::MAX),
                    metadata_json,
                ],
            )?;
            Ok(())
        })
        .await
        .map_err(|e| RuntimeError::InvalidArgument(format!("sqlite worker panicked: {e}")))??;

        Ok(meta)
    }

    /// Looks up artifact metadata and resolves its verified on-disk file path.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::ArtifactNotFound`] when `id` is invalid or absent.
    pub fn get(&self, id: &str) -> Result<(ArtifactMeta, PathBuf)> {
        if Uuid::parse_str(id).is_err() {
            return Err(RuntimeError::ArtifactNotFound(id.to_owned()));
        }
        let guard = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = guard.prepare(
            "SELECT id, capability, model_id, mime_type, extension, size_bytes, title, \
             created_at_unix_s, metadata_json FROM artifacts WHERE id = ?1",
        )?;
        let mut rows = stmt.query(params![id])?;
        let Some(row) = rows.next()? else {
            return Err(RuntimeError::ArtifactNotFound(id.to_owned()));
        };
        let meta = row_to_meta(row)?;
        let path = self.blob_path(&meta.id, &meta.extension);
        Ok((meta, path))
    }

    /// Lists recent history entries, optionally filtered by `capability`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::Sqlite`] on query failure.
    pub fn list_history(
        &self,
        capability: Option<ModelCapability>,
        limit: usize,
    ) -> Result<Vec<HistoryEntry>> {
        let cap_limit = i64::try_from(limit.clamp(1, 500)).unwrap_or(100);
        let guard = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        if let Some(cap) = capability {
            let mut stmt = guard.prepare(
                "SELECT id, capability, model_id, mime_type, extension, size_bytes, title, \
                 created_at_unix_s, metadata_json FROM artifacts WHERE capability = ?1 ORDER BY \
                 created_at_unix_s DESC LIMIT ?2",
            )?;
            let mut rows = stmt.query(params![cap.as_str(), cap_limit])?;
            while let Some(row) = rows.next()? {
                let artifact = row_to_meta(row)?;
                let url = format!("/v1/artifacts/{}", artifact.id);
                out.push(HistoryEntry { artifact, url });
            }
        } else {
            let mut stmt = guard.prepare(
                "SELECT id, capability, model_id, mime_type, extension, size_bytes, title, \
                 created_at_unix_s, metadata_json FROM artifacts ORDER BY created_at_unix_s DESC \
                 LIMIT ?1",
            )?;
            let mut rows = stmt.query(params![cap_limit])?;
            while let Some(row) = rows.next()? {
                let artifact = row_to_meta(row)?;
                let url = format!("/v1/artifacts/{}", artifact.id);
                out.push(HistoryEntry { artifact, url });
            }
        }
        Ok(out)
    }

    /// Async wrapper around [`Self::get`] that offloads the SQLite query and JSON metadata
    /// deserialization onto Tokio's blocking pool so HTTP/SSE workers never stall.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::ArtifactNotFound`] when `id` is invalid or absent, or SQLite errors.
    pub async fn get_async(&self, id: &str) -> Result<(ArtifactMeta, PathBuf)> {
        if Uuid::parse_str(id).is_err() {
            return Err(RuntimeError::ArtifactNotFound(id.to_owned()));
        }
        let store = self.clone();
        let id_owned = id.to_owned();
        tokio::task::spawn_blocking(move || store.get(&id_owned))
            .await
            .map_err(|e| RuntimeError::InvalidArgument(format!("sqlite worker panicked: {e}")))?
    }

    /// Async wrapper around [`Self::list_history`] that offloads the SQLite query and JSON
    /// metadata deserialization onto Tokio's blocking pool.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::Sqlite`] on query failure.
    pub async fn list_history_async(
        &self,
        capability: Option<ModelCapability>,
        limit: usize,
    ) -> Result<Vec<HistoryEntry>> {
        let store = self.clone();
        tokio::task::spawn_blocking(move || store.list_history(capability, limit))
            .await
            .map_err(|e| RuntimeError::InvalidArgument(format!("sqlite worker panicked: {e}")))?
    }

    /// Deletes an artifact from both SQLite and disk.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::ArtifactNotFound`] if `id` does not exist.
    pub async fn delete(&self, id: &str) -> Result<()> {
        let (_, path) = self.get_async(id).await?;
        let conn = Arc::clone(&self.conn);
        let id_owned = id.to_owned();
        tokio::task::spawn_blocking(move || -> Result<()> {
            let guard = conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.execute("DELETE FROM artifacts WHERE id = ?1", params![id_owned])?;
            Ok(())
        })
        .await
        .map_err(|e| RuntimeError::InvalidArgument(format!("sqlite worker panicked: {e}")))??;

        let _ = tokio::fs::remove_file(&path).await;
        Ok(())
    }

    fn blob_path(&self, id: &str, ext: &str) -> PathBuf {
        self.root_dir.join("artifacts").join(format!("{id}.{ext}"))
    }
}

fn sanitize_extension(ext: &str) -> Result<String> {
    let clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    if clean.is_empty() || clean.len() > 16 || !clean.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(RuntimeError::InvalidArgument(format!(
            "invalid artifact extension '{ext}'"
        )));
    }
    Ok(clean)
}

fn row_to_meta(row: &rusqlite::Row<'_>) -> rusqlite::Result<ArtifactMeta> {
    let cap_str: String = row.get(1)?;
    let capability = match cap_str.as_str() {
        "chat" => ModelCapability::Chat,
        "tts" => ModelCapability::Tts,
        "asr" => ModelCapability::Asr,
        "music" => ModelCapability::Music,
        "video" => ModelCapability::Video,
        "image" => ModelCapability::Image,
        "svg" => ModelCapability::Svg,
        "turn-detection" => ModelCapability::TurnDetection,
        "realtime" => ModelCapability::Realtime,
        "decide" => ModelCapability::Decide,
        "embed" => ModelCapability::Embed,
        _ => ModelCapability::Chat,
    };
    let size_i64: i64 = row.get(5)?;
    let created_i64: i64 = row.get(7)?;
    let metadata_str: Option<String> = row.get(8)?;
    let metadata = metadata_str
        .as_deref()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
    Ok(ArtifactMeta {
        id: row.get(0)?,
        capability,
        model_id: row.get(2)?,
        mime_type: row.get(3)?,
        extension: row.get(4)?,
        size_bytes: u64::try_from(size_i64).unwrap_or(0),
        title: row.get(6)?,
        metadata,
        created_at_unix_s: u64::try_from(created_i64).unwrap_or(0),
    })
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::ArtifactStore;
    use crate::{error::RuntimeError, model::ModelCapability};

    #[tokio::test]
    async fn test_should_persist_list_and_delete_artifacts_safely() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let store = ArtifactStore::open(tmp.path())?;

        let meta = store
            .put_bytes(
                ModelCapability::Svg,
                "unlimited-svg-v1",
                "image/svg+xml",
                "svg",
                "logo trace",
                b"<svg></svg>",
            )
            .await?;

        let (fetched, path) = store.get(&meta.id)?;
        assert_eq!(fetched.id, meta.id);
        assert_eq!(tokio::fs::read(&path).await?, b"<svg></svg>");

        let hist = store.list_history(Some(ModelCapability::Svg), 10)?;
        assert_eq!(hist.len(), 1);
        assert_eq!(hist[0].url, format!("/v1/artifacts/{}", meta.id));

        assert!(matches!(
            store.get("../etc/passwd"),
            Err(RuntimeError::ArtifactNotFound(_))
        ));

        store.delete(&meta.id).await?;
        assert!(matches!(
            store.get(&meta.id),
            Err(RuntimeError::ArtifactNotFound(_))
        ));
        Ok(())
    }
}
