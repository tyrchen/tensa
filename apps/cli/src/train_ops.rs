//! Local SQLite training run history (`tensa train runs`) and host memory budget probing.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// One persisted training run entry stored in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainRunRecord {
    /// Unique run identifier (`run_<hex>`).
    pub run_id: String,
    /// Training mode (`sft`, `dpo`, `grpo`, `router`, `cartridge`, `lora`, `head`, `rl`).
    pub mode: String,
    /// Execution target (`local`).
    pub target: String,
    /// Model specification or directory path.
    pub model: String,
    /// Quantization mode (`bf16`, `q8`, `q4`).
    pub quant: String,
    /// LoRA rank or cartridge slots / router layers.
    pub rank: usize,
    /// Lifecycle status (`running`, `succeeded`, `failed`).
    pub status: String,
    /// Output artifact directory.
    pub out_dir: String,
    /// Final JSON metrics summary.
    pub metrics_json: String,
    /// Start Unix timestamp in seconds.
    pub started_at: i64,
    /// Completion Unix timestamp in seconds (if finished).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<i64>,
}

/// SQLite-backed run history store (`~/.local/share/tensa/train_runs.db`).
#[derive(Debug)]
pub struct TrainRunStore {
    conn: Connection,
}

impl TrainRunStore {
    /// Opens (and auto-migrates) the default SQLite training history database, honoring
    /// `TENSA_TRAIN_DB` when set.
    ///
    /// # Errors
    ///
    /// Propagates filesystem or SQLite errors.
    #[allow(clippy::disallowed_methods)]
    pub fn open_default() -> Result<Self> {
        let path = if let Some(custom) = std::env::var_os("TENSA_TRAIN_DB") {
            PathBuf::from(custom)
        } else {
            let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
            base.join("tensa").join("train_runs.db")
        };
        Self::open(&path)
    }

    /// Opens (and auto-migrates) a SQLite training history database at `path`.
    ///
    /// # Errors
    ///
    /// Propagates filesystem or SQLite errors.
    #[allow(clippy::disallowed_methods)]
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create train history directory `{}`",
                    parent.display()
                )
            })?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open train SQLite DB `{}`", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS train_runs (
                 run_id TEXT PRIMARY KEY,
                 mode TEXT NOT NULL,
                 target TEXT NOT NULL,
                 model TEXT NOT NULL,
                 quant TEXT NOT NULL,
                 rank INTEGER NOT NULL,
                 status TEXT NOT NULL,
                 out_dir TEXT NOT NULL,
                 metrics_json TEXT NOT NULL,
                 started_at INTEGER NOT NULL,
                 finished_at INTEGER
             );
             CREATE INDEX IF NOT EXISTS idx_train_runs_started ON train_runs(started_at DESC);",
        )?;
        Ok(Self { conn })
    }

    /// Inserts a newly started run record and returns its generated `run_id`.
    ///
    /// # Errors
    ///
    /// Propagates SQLite write errors.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_run(
        &self,
        mode: &str,
        target: &str,
        model: &str,
        quant: &str,
        rank: usize,
        status: &str,
        out_dir: &Path,
        metrics: &serde_json::Value,
    ) -> Result<String> {
        let run_id = format!("run_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let now = now_unix_i64();
        let rank_i64 = i64::try_from(rank).unwrap_or(0);
        let metrics_json = serde_json::to_string(metrics)?;
        self.conn.execute(
            "INSERT INTO train_runs
             (run_id, mode, target, model, quant, rank, status, out_dir,
              metrics_json, started_at, finished_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, NULL)",
            params![
                run_id,
                mode,
                target,
                model,
                quant,
                rank_i64,
                status,
                out_dir.display().to_string(),
                metrics_json,
                now,
            ],
        )?;
        Ok(run_id)
    }

    /// Updates a run's completion status and final metrics JSON.
    ///
    /// # Errors
    ///
    /// Propagates SQLite write errors.
    pub fn finish_run(
        &self,
        run_id: &str,
        status: &str,
        metrics: &serde_json::Value,
    ) -> Result<()> {
        let now = now_unix_i64();
        let metrics_json = serde_json::to_string(metrics)?;
        self.conn.execute(
            "UPDATE train_runs
             SET status = ?1,
                 metrics_json = ?2,
                 finished_at = ?3
             WHERE run_id = ?4",
            params![status, metrics_json, now, run_id],
        )?;
        Ok(())
    }

    /// Starts a tracked local run guarded by [`TrainRunGuard`]: if the guard is dropped before
    /// [`TrainRunGuard::succeed`] is called (e.g., on an early `?` error return), the run is
    /// automatically finalized as `failed` so no zombie `running` rows remain in SQLite.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn start_guarded(
        self,
        mode: &str,
        target: &str,
        model: &str,
        quant: &str,
        rank: usize,
        out_dir: &Path,
        init_metrics: &serde_json::Value,
    ) -> TrainRunGuard {
        let run_id = self
            .insert_run(
                mode,
                target,
                model,
                quant,
                rank,
                "running",
                out_dir,
                init_metrics,
            )
            .ok();
        TrainRunGuard {
            store: Some(self),
            run_id,
            finished: false,
        }
    }

    /// Returns the `limit` most recent training runs ordered newest-first.
    ///
    /// # Errors
    ///
    /// Propagates SQLite query errors.
    pub fn list_recent(&self, limit: usize) -> Result<Vec<TrainRunRecord>> {
        let cap = i64::try_from(limit.clamp(1, 500)).unwrap_or(50);
        let mut stmt = self.conn.prepare(
            "SELECT run_id, mode, target, model, quant, rank, status, out_dir,
                    metrics_json, started_at, finished_at
             FROM train_runs
             ORDER BY started_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![cap], |row| {
            let rank_raw: i64 = row.get(5)?;
            Ok(TrainRunRecord {
                run_id: row.get(0)?,
                mode: row.get(1)?,
                target: row.get(2)?,
                model: row.get(3)?,
                quant: row.get(4)?,
                rank: usize::try_from(rank_raw).unwrap_or(0),
                status: row.get(6)?,
                out_dir: row.get(7)?,
                metrics_json: row.get(8)?,
                started_at: row.get(9)?,
                finished_at: row.get(10)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }
}

/// RAII guard finalizing a SQLite training run as `failed` on early error unwind unless
/// [`Self::succeed`] is explicitly called.
#[derive(Debug)]
pub struct TrainRunGuard {
    store: Option<TrainRunStore>,
    run_id: Option<String>,
    finished: bool,
}

impl TrainRunGuard {
    /// No-op guard used when the SQLite history database is unavailable.
    #[must_use]
    pub const fn noop() -> Self {
        Self {
            store: None,
            run_id: None,
            finished: true,
        }
    }

    /// Marks the run as `succeeded` with final summary metrics.
    pub fn succeed(mut self, metrics: &serde_json::Value) {
        if let (Some(store), Some(rid)) = (self.store.as_ref(), self.run_id.as_deref()) {
            let _ = store.finish_run(rid, "succeeded", metrics);
        }
        self.finished = true;
    }
}

impl Drop for TrainRunGuard {
    fn drop(&mut self) {
        if !self.finished
            && let (Some(store), Some(rid)) = (self.store.as_ref(), self.run_id.as_deref())
        {
            let _ = store.finish_run(
                rid,
                "failed",
                &serde_json::json!({ "error": "aborted before completion" }),
            );
        }
    }
}

/// Estimates usable local GPU memory budget in bytes without initializing a GPU context
/// (`0` when unknown, letting [`tensa_lm_train::estimate_training_plan`] apply its conservative
/// default).
#[must_use]
#[allow(clippy::disallowed_types)]
pub fn probe_local_vram_budget_bytes() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            && out.status.success()
            && let Ok(txt) = std::str::from_utf8(&out.stdout)
            && let Ok(total) = txt.trim().parse::<u64>()
        {
            // Apple Silicon wired GPU working set is ~75% of unified system memory.
            return usize::try_from((total / 4) * 3).unwrap_or(0);
        }
    }
    0
}

fn now_unix_i64() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_persist_and_list_train_runs_in_sqlite() {
        let tmp = tempfile::tempdir().expect("tmp");
        let db = tmp.path().join("runs.db");
        let store = TrainRunStore::open(&db).expect("open");

        let id1 = store
            .insert_run(
                "sft",
                "local",
                "deepseek-r1-1.5b",
                "q4",
                16,
                "running",
                Path::new("/tmp/out1"),
                &serde_json::json!({"steps": 0}),
            )
            .expect("insert1");
        store
            .finish_run(
                &id1,
                "succeeded",
                &serde_json::json!({"finalNll": 0.035, "tokPerSec": 523.0}),
            )
            .expect("finish1");

        let id2 = store
            .insert_run(
                "grpo",
                "local",
                "deepseek-r1-1.5b",
                "q4",
                16,
                "running",
                Path::new("/tmp/out2"),
                &serde_json::json!({}),
            )
            .expect("insert2");

        let runs = store.list_recent(10).expect("list");
        assert_eq!(runs.len(), 2);
        assert!(
            runs.iter()
                .any(|r| r.run_id == id1 && r.status == "succeeded")
        );
        assert!(
            runs.iter()
                .any(|r| r.run_id == id2 && r.status == "running")
        );
    }

    #[test]
    fn test_should_mark_guarded_run_failed_on_early_drop() {
        let tmp = tempfile::tempdir().expect("tmp");
        let db = tmp.path().join("guard.db");
        {
            let store = TrainRunStore::open(&db).expect("open");
            let _guard = store.start_guarded(
                "sft",
                "local",
                "deepseek-r1-1.5b",
                "q4",
                16,
                Path::new("/tmp/out_abort"),
                &serde_json::json!({}),
            );
            // Dropped without `.succeed(...)` -> simulates early `?` error exit.
        }
        let store = TrainRunStore::open(&db).expect("reopen");
        let runs = store.list_recent(10).expect("list");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, "failed");
        assert!(runs[0].finished_at.is_some());
    }
}
