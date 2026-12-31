//! SQLite-persisted training run history (`/v1/train/runs` and `/v1/train/runs/{id}/details`).

use std::path::{Path as FsPath, PathBuf};

use axum::{
    Json,
    extract::{Path, Query},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use tensa_server::routes::api_error;

use crate::train::types::{TrainApiError, now_unix_s, validate_identifier};

#[derive(Debug, Deserialize)]
pub(in crate::train) struct ListRunsQuery {
    #[serde(default = "default_runs_limit")]
    limit: usize,
}

const fn default_runs_limit() -> usize {
    50
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TrainRunHistoryRow {
    run_id: String,
    mode: String,
    target: String,
    model: String,
    quant: String,
    rank: usize,
    status: String,
    out_dir: String,
    metrics_json: String,
    started_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    finished_at: Option<i64>,
}

#[allow(clippy::disallowed_methods)]
fn train_runs_db_path() -> PathBuf {
    if let Some(custom) = std::env::var_os("TENSA_TRAIN_DB") {
        PathBuf::from(custom)
    } else {
        let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
        base.join("tensa").join("train_runs.db")
    }
}

#[allow(clippy::disallowed_methods)]
fn open_train_runs_db_rw() -> Option<rusqlite::Connection> {
    let path = train_runs_db_path();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let conn = rusqlite::Connection::open(&path).ok()?;
    let _ = conn.execute_batch(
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
    );
    Some(conn)
}

pub(super) fn record_train_run_start(
    run_id: &str,
    mode: &str,
    model: &str,
    quant: &str,
    rank: usize,
    out_dir: &FsPath,
) {
    let Some(conn) = open_train_runs_db_rw() else {
        return;
    };
    let started_at = i64::try_from(now_unix_s()).unwrap_or(0);
    let rank_i64 = i64::try_from(rank).unwrap_or(0);
    let _ = conn.execute(
        "INSERT OR REPLACE INTO train_runs
         (run_id, mode, target, model, quant, rank, status, out_dir, metrics_json, started_at, \
         finished_at)
         VALUES (?1, ?2, 'local', ?3, ?4, ?5, 'running', ?6, '{}', ?7, NULL)",
        rusqlite::params![
            run_id,
            mode,
            model,
            quant,
            rank_i64,
            out_dir.display().to_string(),
            started_at
        ],
    );
}

pub(super) fn record_train_run_finish(run_id: &str, status: &str, metrics: &serde_json::Value) {
    let Some(conn) = open_train_runs_db_rw() else {
        return;
    };
    let finished_at = i64::try_from(now_unix_s()).unwrap_or(0);
    let metrics_str = serde_json::to_string(metrics).unwrap_or_else(|_| "{}".to_owned());
    let _ = conn.execute(
        "UPDATE train_runs SET status = ?1, metrics_json = ?2, finished_at = ?3 WHERE run_id = ?4",
        rusqlite::params![status, metrics_str, finished_at, run_id],
    );
}

#[allow(clippy::disallowed_methods)]
fn read_train_runs_sync(limit: usize) -> Result<Vec<TrainRunHistoryRow>, String> {
    let path = train_runs_db_path();
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let conn = rusqlite::Connection::open_with_flags(
        &path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| format!("failed to open train_runs.db: {e}"))?;
    let cap = i64::try_from(limit.clamp(1, 200)).unwrap_or(50);
    let mut stmt = match conn.prepare(
        "SELECT run_id, mode, target, model, quant, rank, status, out_dir,
                metrics_json, started_at, finished_at
         FROM train_runs
         ORDER BY started_at DESC
         LIMIT ?1",
    ) {
        Ok(s) => s,
        Err(_) => return Ok(Vec::new()),
    };
    let rows = stmt
        .query_map(rusqlite::params![cap], |row| {
            let rank_raw: i64 = row.get(5)?;
            Ok(TrainRunHistoryRow {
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
        })
        .map_err(|e| format!("failed to query train_runs: {e}"))?;
    let mut out = Vec::new();
    for item in rows {
        out.push(item.map_err(|e| format!("failed to decode train_runs row: {e}"))?);
    }
    Ok(out)
}

pub(in crate::train) async fn list_train_runs(Query(q): Query<ListRunsQuery>) -> Response {
    let limit = q.limit.clamp(1, 200);
    match tokio::task::spawn_blocking(move || read_train_runs_sync(limit)).await {
        Ok(Ok(runs)) => (StatusCode::OK, Json(serde_json::json!({ "runs": runs }))).into_response(),
        Ok(Err(err)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "train_runs_error", err),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "train_runs_error",
            format!("history task panicked: {err}"),
        ),
    }
}

/// `GET /v1/train/runs/{id}/details` — replays persisted `metrics.jsonl` curves and
/// `eval_report.json` Before/After samples for any historical run recorded in `train_runs.db`.
#[allow(clippy::disallowed_methods)]
pub(in crate::train) async fn get_train_run_details(Path(id): Path<String>) -> Response {
    if let Err(e) = validate_identifier(&id, "run id") {
        return e.into_response();
    }
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let db_path = train_runs_db_path();
        if !db_path.is_file() {
            return Err(format!("run `{id}` not found"));
        }
        let conn = rusqlite::Connection::open_with_flags(
            &db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| e.to_string())?;
        let out_dir: String = conn
            .query_row(
                "SELECT out_dir FROM train_runs WHERE run_id = ?1",
                rusqlite::params![id],
                |row| row.get(0),
            )
            .map_err(|_| format!("run `{id}` not found"))?;
        let dir = PathBuf::from(&out_dir);
        let mut metrics = Vec::new();
        if let Ok(raw) = std::fs::read_to_string(dir.join("metrics.jsonl")) {
            for line in raw.lines().take(2000) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(line.trim()) {
                    metrics.push(val);
                }
            }
        }
        let report: Option<serde_json::Value> =
            std::fs::read_to_string(dir.join("eval_report.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        Ok(serde_json::json!({
            "runId": id,
            "outDir": out_dir,
            "metrics": metrics,
            "report": report,
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => TrainApiError::not_found(e).into_response(),
        Err(e) => TrainApiError::internal(format!("details task failed: {e}")).into_response(),
    }
}
