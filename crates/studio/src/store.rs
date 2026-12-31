//! Unified SQLite persistence and live telemetry broadcast hub for Studio Phase 4.
//!
//! Handles automatic silent schema creation and forward migration on open so existing
//! databases upgrade seamlessly without manual operator steps.
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
    time::Duration,
};

use rusqlite::Connection;
use tokio::sync::broadcast;

use crate::{error::StudioError, telemetry::TelemetryStreamFrame};

const CURRENT_SCHEMA_VERSION: i64 = 2;
const TELEMETRY_CHANNEL_CAPACITY: usize = 256;

/// Shared Studio Phase 4 persistence handle and real-time telemetry broadcast hub.
#[derive(Debug, Clone)]
pub struct StudioStore {
    db_path: Arc<PathBuf>,
    telemetry_channels: Arc<RwLock<HashMap<String, broadcast::Sender<TelemetryStreamFrame>>>>,
}

impl StudioStore {
    /// Opens a Studio store backed by the default `~/.tensa/studio_phase4.sqlite3` database.
    #[must_use]
    pub fn default_store() -> Self {
        Self::new(default_studio_db_path())
    }

    /// Creates a Studio store backed by a specific SQLite file path.
    #[must_use]
    pub fn new(db_path: PathBuf) -> Self {
        Self {
            db_path: Arc::new(db_path),
            telemetry_channels: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Returns the configured SQLite database file path.
    #[must_use]
    pub fn db_path(&self) -> &Path {
        self.db_path.as_path()
    }

    /// Opens a SQLite connection and runs automatic silent schema migrations.
    #[allow(clippy::disallowed_methods)]
    pub fn open_conn(&self) -> Result<Connection, StudioError> {
        if let Some(parent) = self.db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                StudioError::internal(
                    "db_dir_error",
                    format!("failed to create studio db dir: {e}"),
                )
            })?;
        }
        let conn = Connection::open(self.db_path.as_path()).map_err(|e| {
            StudioError::internal("db_open_error", format!("failed to open studio db: {e}"))
        })?;
        conn.busy_timeout(Duration::from_secs(5)).map_err(|e| {
            StudioError::internal("db_config_error", format!("busy_timeout failed: {e}"))
        })?;
        let _ = conn.pragma_update(None, "journal_mode", "WAL");
        let _ = conn.pragma_update(None, "foreign_keys", "ON");
        migrate_schema(&conn)?;
        Ok(conn)
    }

    /// Returns (or lazily creates) the live broadcast channel for a training run's telemetry.
    pub fn telemetry_sender(&self, run_id: &str) -> broadcast::Sender<TelemetryStreamFrame> {
        if let Ok(guard) = self.telemetry_channels.read()
            && let Some(tx) = guard.get(run_id)
        {
            return tx.clone();
        }
        if let Ok(mut guard) = self.telemetry_channels.write() {
            return guard
                .entry(run_id.to_owned())
                .or_insert_with(|| broadcast::channel(TELEMETRY_CHANNEL_CAPACITY).0)
                .clone();
        }
        broadcast::channel(TELEMETRY_CHANNEL_CAPACITY).0
    }

    /// Subscribes to real-time telemetry frames for `run_id`.
    pub fn subscribe_telemetry(&self, run_id: &str) -> broadcast::Receiver<TelemetryStreamFrame> {
        self.telemetry_sender(run_id).subscribe()
    }

    /// Publishes a live telemetry frame to active SSE subscribers for `run_id`.
    pub fn publish_telemetry(&self, run_id: &str, frame: TelemetryStreamFrame) {
        let tx = self.telemetry_sender(run_id);
        let _ = tx.send(frame);
    }
}

/// Default SQLite path for Studio Phase 4 state (`~/.tensa/studio_phase4.sqlite3`).
#[must_use]
pub fn default_studio_db_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".tensa")
        .join("studio_phase4.sqlite3")
}

fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>, StudioError> {
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| {
            StudioError::internal("db_migrate_error", format!("table_info failed: {e}"))
        })?;
    let rows = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|e| StudioError::internal("db_migrate_error", format!("table_info query: {e}")))?;
    let mut cols = HashSet::new();
    for r in rows {
        cols.insert(
            r.map_err(|e| StudioError::internal("db_migrate_error", format!("col read: {e}")))?,
        );
    }
    Ok(cols)
}

fn ensure_column(
    conn: &Connection,
    table: &str,
    existing: &HashSet<String>,
    col_name: &str,
    col_def: &str,
) -> Result<(), StudioError> {
    if !existing.contains(col_name) {
        conn.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {col_name} {col_def}"),
            [],
        )
        .map_err(|e| {
            StudioError::internal(
                "db_migrate_error",
                format!("failed to add column {table}.{col_name}: {e}"),
            )
        })?;
    }
    Ok(())
}

/// Idempotently creates and upgrades all Studio Phase 4 SQLite tables and columns.
pub fn migrate_schema(conn: &Connection) -> Result<(), StudioError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS flywheel_samples (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL DEFAULT 'serve',
            model_id TEXT NOT NULL,
            status_code INTEGER NOT NULL DEFAULT 200,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            score REAL,
            verdict TEXT NOT NULL DEFAULT 'good',
            tags_json TEXT NOT NULL DEFAULT '[]',
            prompt TEXT NOT NULL,
            original_output TEXT NOT NULL,
            ideal_output TEXT,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at_unix_s INTEGER NOT NULL,
            updated_at_unix_s INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_fw_samples_model_created
            ON flywheel_samples (model_id, created_at_unix_s DESC);
        CREATE INDEX IF NOT EXISTS idx_fw_samples_verdict
            ON flywheel_samples (verdict, created_at_unix_s DESC);

        CREATE TABLE IF NOT EXISTS flywheel_snapshots (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            format TEXT NOT NULL,
            item_ids_json TEXT NOT NULL,
            record_count INTEGER NOT NULL,
            skipped_duplicates INTEGER NOT NULL DEFAULT 0,
            sha256_digest TEXT NOT NULL,
            jsonl_content TEXT NOT NULL,
            output_path TEXT,
            filter_summary_json TEXT NOT NULL DEFAULT '{}',
            created_at_unix_s INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS flywheel_jobs (
            job_id TEXT PRIMARY KEY,
            flywheel_snapshot_id TEXT NOT NULL,
            snapshot_sha256 TEXT NOT NULL,
            base_model TEXT NOT NULL,
            method TEXT NOT NULL,
            hyperparams_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL,
            artifact_id TEXT NOT NULL,
            created_at_unix_s INTEGER NOT NULL,
            updated_at_unix_s INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS flywheel_artifacts (
            artifact_id TEXT PRIMARY KEY,
            slot TEXT NOT NULL,
            flywheel_snapshot_id TEXT NOT NULL,
            training_job_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            state TEXT NOT NULL,
            eval_gate_json TEXT,
            hot_mount_ready INTEGER NOT NULL DEFAULT 0,
            force_audit_reason TEXT,
            previous_promoted_artifact_id TEXT,
            created_at_unix_s INTEGER NOT NULL,
            updated_at_unix_s INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_fw_artifacts_slot_state
            ON flywheel_artifacts (slot, state);

        CREATE TABLE IF NOT EXISTS flywheel_promotion_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            artifact_id TEXT NOT NULL,
            slot TEXT NOT NULL,
            from_state TEXT NOT NULL,
            to_state TEXT NOT NULL,
            forced INTEGER NOT NULL DEFAULT 0,
            reason TEXT,
            actor TEXT NOT NULL DEFAULT 'studio',
            created_at_unix_s INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS arena_runs (
            run_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            baseline_model TEXT NOT NULL,
            candidate_models_json TEXT NOT NULL,
            regression_threshold REAL NOT NULL DEFAULT 0.05,
            payload_json TEXT NOT NULL,
            created_at_unix_s INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS arena_votes (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            case_id TEXT NOT NULL,
            candidate_model TEXT NOT NULL,
            winner TEXT NOT NULL,
            notes TEXT,
            exported_sample_id TEXT,
            created_at_unix_s INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_arena_votes_run
            ON arena_votes (run_id, created_at_unix_s DESC);

        CREATE TABLE IF NOT EXISTS telemetry_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            step INTEGER NOT NULL,
            timestamp_unix_ms INTEGER NOT NULL,
            loss REAL,
            grad_norm REAL,
            learning_rate REAL,
            hbm_bandwidth_gbps REAL,
            hbm_utilization_pct REAL,
            tensor_core_mfu_pct REAL,
            effective_non_pad_token_pct REAL,
            tokens_per_sec REAL,
            step_time_ms REAL,
            vram_used_mib REAL,
            vram_total_mib REAL,
            cuda_graph_replays INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_telemetry_run_step
            ON telemetry_points (run_id, step ASC, id ASC);",
    )
    .map_err(|e| {
        StudioError::internal(
            "db_migrate_error",
            format!("failed to initialize studio schema: {e}"),
        )
    })?;

    // Automatic silent column migration for pre-v2 legacy tables.
    let current_ver: i64 = conn
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .unwrap_or(0);
    if current_ver < CURRENT_SCHEMA_VERSION {
        let sample_cols = table_columns(conn, "flywheel_samples")?;
        ensure_column(
            conn,
            "flywheel_samples",
            &sample_cols,
            "status_code",
            "INTEGER NOT NULL DEFAULT 200",
        )?;
        ensure_column(
            conn,
            "flywheel_samples",
            &sample_cols,
            "latency_ms",
            "REAL NOT NULL DEFAULT 0.0",
        )?;
        ensure_column(conn, "flywheel_samples", &sample_cols, "score", "REAL")?;
        ensure_column(
            conn,
            "flywheel_samples",
            &sample_cols,
            "tags_json",
            "TEXT NOT NULL DEFAULT '[]'",
        )?;
        ensure_column(
            conn,
            "flywheel_samples",
            &sample_cols,
            "updated_at_unix_s",
            "INTEGER NOT NULL DEFAULT 0",
        )?;

        let artifact_cols = table_columns(conn, "flywheel_artifacts")?;
        ensure_column(
            conn,
            "flywheel_artifacts",
            &artifact_cols,
            "hot_mount_ready",
            "INTEGER NOT NULL DEFAULT 0",
        )?;
        ensure_column(
            conn,
            "flywheel_artifacts",
            &artifact_cols,
            "force_audit_reason",
            "TEXT",
        )?;
        ensure_column(
            conn,
            "flywheel_artifacts",
            &artifact_cols,
            "previous_promoted_artifact_id",
            "TEXT",
        )?;

        let _ = conn.pragma_update(None, "user_version", CURRENT_SCHEMA_VERSION);
    }
    Ok(())
}
