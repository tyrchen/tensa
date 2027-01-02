//! SQLite-backed Multimodal Inference -> Training Feedback Flywheel Store
//! (`/v1/train/feedback`, `/v1/train/feedback/{id}`, `/v1/train/feedback/promote`).
//!
//! Captures user thumbs-up, thumbs-down, ideal-reply edits, ASR transcript corrections, and
//! System-1 Decide label overrides directly from Studio workbenches and promotes deduplicated
//! SFT / DPO / ASR datasets directly into Train Studio with zero manual JSONL stitching.
#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    path::{Path as FsPath, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tensa_server::{TensaServerState, routes::api_error};
use uuid::Uuid;

use crate::train_extras::validate_scoped_path;

const MAX_TEXT_BYTES: usize = 64 * 1024;
const MAX_MODEL_ID_BYTES: usize = 256;
const MAX_METADATA_BYTES: usize = 16 * 1024;
const MAX_LIST_LIMIT: usize = 500;
const MAX_INLINE_PROMOTE_BYTES: usize = 512 * 1024;
const MAX_TAGS: usize = 24;
const MAX_TAG_BYTES: usize = 48;

/// Allowed inference workbench sources feeding the feedback flywheel.
const VALID_SOURCES: [&str; 6] = ["chat", "asr", "decide", "speech", "serve", "arena"];

fn normalize_rating(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "positive" | "good" => Some("positive"),
        "negative" | "bad" => Some("negative"),
        "corrected" | "edited" => Some("corrected"),
        _ => None,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// One persisted feedback record captured from an inference workbench.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FeedbackItem {
    /// Unique record identifier (`fb_<hex>`).
    pub id: String,
    /// Originating workbench (`"chat"`, `"asr"`, `"decide"`, `"speech"`).
    pub source: String,
    /// Rating (`"positive"`, `"negative"`, `"corrected"`).
    pub rating: String,
    /// Model identifier that produced `original_output`.
    pub model_id: String,
    /// Input prompt, audio path/label, or decision state + query.
    pub prompt: String,
    /// Original model output before any user edit.
    pub original_output: String,
    /// Optional user-edited ideal reply / corrected transcript / ground-truth label.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ideal_output: Option<String>,
    /// Optional structured workbench metadata (e.g. `audioPath`, `systemPrompt`, `questionName`).
    pub metadata: serde_json::Value,
    /// Optional HTTP status code observed on production traffic.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_code: Option<u16>,
    /// Optional serving latency in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<f64>,
    /// Optional automated score (`0.0..=1.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// Structured curation tags.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_s: u64,
}

/// Aggregate flywheel readiness counters across modalities.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FeedbackSummary {
    /// Total persisted feedback entries.
    pub total: usize,
    /// Entries from Chat workbench.
    pub chat: usize,
    /// Entries from Transcribe (ASR) workbench.
    pub asr: usize,
    /// Entries from Decide workbench.
    pub decide: usize,
    /// Entries from Speech workbench.
    pub speech: usize,
    /// Entries ready for SFT export (`positive` or `corrected` with non-empty target).
    pub sft_ready: usize,
    /// Entries ready for DPO export (`corrected` with `ideal_output != original_output`).
    pub dpo_ready: usize,
}

/// Request payload for `POST /v1/train/feedback`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateFeedbackRequest {
    /// Source workbench (`chat`, `asr`, `decide`, `speech`).
    pub source: String,
    /// Rating (`positive`, `negative`, `corrected`).
    pub rating: String,
    /// Model ID.
    pub model_id: String,
    /// Input prompt / scenario / audio reference.
    pub prompt: String,
    /// Original model output.
    pub original_output: String,
    /// Optional edited ideal output.
    #[serde(default)]
    pub ideal_output: Option<String>,
    /// Optional structured metadata.
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
    /// Optional HTTP status code (`100..=599`).
    #[serde(default)]
    pub status_code: Option<u16>,
    /// Optional serving latency in milliseconds.
    #[serde(default)]
    pub latency_ms: Option<f64>,
    /// Optional automated score (`0.0..=1.0`).
    #[serde(default)]
    pub score: Option<f64>,
    /// Optional curation tags.
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Query parameters for `GET /v1/train/feedback`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListFeedbackQuery {
    /// Optional source filter (`chat`, `asr`, `decide`, `speech`, `serve`, `arena`).
    #[serde(default)]
    pub source: Option<String>,
    /// Optional model filter.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional rating/verdict filter (`positive`/`good`, `negative`/`bad`, `corrected`/`edited`).
    #[serde(default)]
    pub rating: Option<String>,
    /// Optional tag filter.
    #[serde(default)]
    pub tag: Option<String>,
    /// Optional keyword filter across prompt/output/idealOutput.
    #[serde(default)]
    pub q: Option<String>,
    /// Optional minimum score filter.
    #[serde(default)]
    pub min_score: Option<f64>,
    /// Optional maximum score filter.
    #[serde(default)]
    pub max_score: Option<f64>,
    /// Optional exact status code filter.
    #[serde(default)]
    pub status_code: Option<u16>,
    /// Maximum items to return (`1..=500`, default `100`).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Request payload for `POST /v1/train/feedback/promote`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PromoteFeedbackRequest {
    /// Optional source filter (`chat`, `asr`, `decide`, `speech`); defaults to all matching.
    #[serde(default)]
    pub source: Option<String>,
    /// Target dataset format (`"sft"`, `"dpo"`, or `"asr"`; defaults to `"sft"`).
    #[serde(default)]
    pub format: Option<String>,
    /// Optional output directory for the promoted JSONL file (defaults to `./flywheel_curated`).
    #[serde(default)]
    pub out_dir: Option<String>,
    /// Optional cap on exported rows (`1..=5000`, default `1000`).
    #[serde(default)]
    pub max_items: Option<usize>,
}

/// Response returned by `POST /v1/train/feedback/promote`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PromoteFeedbackResponse {
    /// Path to the generated JSONL dataset file on disk.
    pub dataset_path: String,
    /// Exported dataset kind (`"sft"`, `"dpo"`, or `"asr"`).
    pub format: String,
    /// Number of deduplicated training examples written.
    pub exported_count: usize,
    /// Number of duplicate rows skipped.
    pub skipped_duplicates: usize,
    /// Inline JSONL preview (full content when <= 512 KiB) ready for Studio Wizard Table
    /// Inspector.
    pub inline_jsonl: String,
    /// Deterministic SHA-256 content digest of the promoted JSONL file.
    pub sha256_digest: String,
    /// Deterministic versioned snapshot identifier derived from `sha256_digest`.
    pub snapshot_id: String,
}

fn default_feedback_db_path() -> PathBuf {
    let base = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".tensa");
    base.join("flywheel_feedback.sqlite3")
}

/// Computes the aggregate feedback summary from the default SQLite store.
pub(crate) fn feedback_summary_default() -> Result<FeedbackSummary, String> {
    let conn = open_db(&default_feedback_db_path())?;
    compute_summary(&conn)
}

/// Promotes curated feedback directly from the default SQLite store into `out_dir`.
pub(crate) fn promote_feedback_default(
    out_dir: &FsPath,
    source_filter: Option<&str>,
    format: &str,
    max_items: usize,
) -> Result<PromoteFeedbackResponse, (StatusCode, &'static str, String)> {
    promote_feedback_at(
        &default_feedback_db_path(),
        out_dir,
        source_filter,
        format,
        max_items,
    )
}

#[allow(clippy::disallowed_methods)]
fn open_db(path: &FsPath) -> Result<Connection, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create feedback db dir: {e}"))?;
    }
    let conn = Connection::open(path).map_err(|e| format!("failed to open feedback db: {e}"))?;
    conn.busy_timeout(Duration::from_secs(5))
        .map_err(|e| format!("failed to set busy_timeout: {e}"))?;
    let _ = conn.pragma_update(None, "journal_mode", "WAL");
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS flywheel_feedback (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            rating TEXT NOT NULL,
            model_id TEXT NOT NULL,
            prompt TEXT NOT NULL,
            original_output TEXT NOT NULL,
            ideal_output TEXT,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at_unix_s INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_flywheel_source_created
            ON flywheel_feedback (source, created_at_unix_s DESC);",
    )
    .map_err(|e| format!("failed to initialize feedback schema: {e}"))?;
    // Automatic silent forward schema migration for Phase 4 traffic/curation columns.
    let mut existing_cols = HashSet::new();
    {
        let mut stmt = conn
            .prepare("PRAGMA table_info(flywheel_feedback)")
            .map_err(|e| format!("table_info failed: {e}"))?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(|e| format!("table_info query failed: {e}"))?;
        for r in rows {
            existing_cols.insert(r.map_err(|e| format!("col decode failed: {e}"))?);
        }
    }
    for (col, ddl) in [
        ("status_code", "INTEGER"),
        ("latency_ms", "REAL"),
        ("score", "REAL"),
        ("tags_json", "TEXT NOT NULL DEFAULT '[]'"),
    ] {
        if !existing_cols.contains(col) {
            conn.execute(
                &format!("ALTER TABLE flywheel_feedback ADD COLUMN {col} {ddl}"),
                [],
            )
            .map_err(|e| format!("silent migration for {col} failed: {e}"))?;
        }
    }
    Ok(conn)
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn compute_summary(conn: &Connection) -> Result<FeedbackSummary, String> {
    let mut stmt = conn
        .prepare("SELECT source, rating, original_output, ideal_output FROM flywheel_feedback")
        .map_err(|e| format!("summary prepare failed: {e}"))?;
    let rows = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
            ))
        })
        .map_err(|e| format!("summary query failed: {e}"))?;
    let mut s = FeedbackSummary::default();
    for item in rows {
        let (source, rating, orig, ideal) = item.map_err(|e| format!("row decode failed: {e}"))?;
        s.total += 1;
        match source.as_str() {
            "chat" => s.chat += 1,
            "asr" => s.asr += 1,
            "decide" => s.decide += 1,
            "speech" => s.speech += 1,
            _ => {}
        }
        let ideal_trimmed = ideal.as_deref().map(str::trim).filter(|v| !v.is_empty());
        if rating == "positive" || (rating == "corrected" && ideal_trimmed.is_some()) {
            s.sft_ready += 1;
        }
        if rating == "corrected"
            && let Some(chosen) = ideal_trimmed
            && chosen != orig.trim()
        {
            s.dpo_ready += 1;
        }
    }
    Ok(s)
}

fn list_items_from_conn(
    conn: &Connection,
    source: Option<&str>,
    limit: usize,
) -> Result<Vec<FeedbackItem>, String> {
    let limit_i64 = i64::try_from(limit.clamp(1, MAX_LIST_LIMIT)).unwrap_or(100);
    let mut items = Vec::new();
    let parse_row = |row: &rusqlite::Row<'_>| -> rusqlite::Result<FeedbackItem> {
        let meta_str: String = row.get(7)?;
        let metadata: serde_json::Value =
            serde_json::from_str(&meta_str).unwrap_or_else(|_| serde_json::json!({}));
        let created_i64: i64 = row.get(8)?;
        let status_i64: Option<i64> = row.get(9)?;
        let tags_str: String = row.get(12)?;
        let tags: Vec<String> = serde_json::from_str(&tags_str).unwrap_or_default();
        Ok(FeedbackItem {
            id: row.get(0)?,
            source: row.get(1)?,
            rating: row.get(2)?,
            model_id: row.get(3)?,
            prompt: row.get(4)?,
            original_output: row.get(5)?,
            ideal_output: row.get(6)?,
            metadata,
            status_code: status_i64.and_then(|v| u16::try_from(v).ok()),
            latency_ms: row.get(10)?,
            score: row.get(11)?,
            tags,
            created_at_unix_s: u64::try_from(created_i64).unwrap_or(0),
        })
    };

    if let Some(src) = source {
        let mut stmt = conn
            .prepare(
                "SELECT id, source, rating, model_id, prompt, original_output, ideal_output,
                        metadata_json, created_at_unix_s, status_code, latency_ms, score, tags_json
                 FROM flywheel_feedback
                 WHERE source = ?1
                 ORDER BY created_at_unix_s DESC
                 LIMIT ?2",
            )
            .map_err(|e| format!("list query prepare failed: {e}"))?;
        let rows = stmt
            .query_map(params![src, limit_i64], parse_row)
            .map_err(|e| format!("list query failed: {e}"))?;
        for r in rows {
            items.push(r.map_err(|e| format!("row decode failed: {e}"))?);
        }
    } else {
        let mut stmt = conn
            .prepare(
                "SELECT id, source, rating, model_id, prompt, original_output, ideal_output,
                        metadata_json, created_at_unix_s, status_code, latency_ms, score, tags_json
                 FROM flywheel_feedback
                 ORDER BY created_at_unix_s DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("list query prepare failed: {e}"))?;
        let rows = stmt
            .query_map(params![limit_i64], parse_row)
            .map_err(|e| format!("list query failed: {e}"))?;
        for r in rows {
            items.push(r.map_err(|e| format!("row decode failed: {e}"))?);
        }
    }
    Ok(items)
}

fn insert_feedback_at(
    db_path: &FsPath,
    req: CreateFeedbackRequest,
) -> Result<(FeedbackItem, FeedbackSummary), (StatusCode, &'static str, String)> {
    let source = req.source.trim().to_ascii_lowercase();
    if !VALID_SOURCES.contains(&source.as_str()) {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_source",
            format!("source must be one of {:?}", VALID_SOURCES),
        ));
    }
    let Some(norm_rating) = normalize_rating(&req.rating) else {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_rating",
            "rating must be `positive`/`good`, `negative`/`bad`, or `corrected`/`edited`"
                .to_owned(),
        ));
    };
    let rating = norm_rating.to_owned();
    if let Some(sc) = req.status_code
        && !(100..=599).contains(&sc)
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_status_code",
            "statusCode must be in 100..=599".to_owned(),
        ));
    }
    if let Some(lat) = req.latency_ms
        && (!lat.is_finite() || lat < 0.0 || lat > 3_600_000.0)
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_latency_ms",
            "latencyMs must be finite and in 0..=3600000".to_owned(),
        ));
    }
    if let Some(sc) = req.score
        && (!sc.is_finite() || !(0.0..=1.0).contains(&sc))
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_score",
            "score must be finite and in 0.0..=1.0".to_owned(),
        ));
    }
    if req.tags.len() > MAX_TAGS {
        return Err((
            StatusCode::BAD_REQUEST,
            "too_many_tags",
            format!("tags must contain <= {MAX_TAGS} items"),
        ));
    }
    let mut tags = Vec::with_capacity(req.tags.len());
    for raw_tag in req.tags {
        let t = raw_tag.trim().to_ascii_lowercase();
        if t.is_empty() {
            continue;
        }
        if t.len() > MAX_TAG_BYTES
            || !t
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
        {
            return Err((
                StatusCode::BAD_REQUEST,
                "invalid_tag",
                format!("tag `{t}` must be 1..={MAX_TAG_BYTES} ASCII chars"),
            ));
        }
        if !tags.contains(&t) {
            tags.push(t);
        }
    }
    let model_id = req.model_id.trim().to_owned();
    if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_model_id",
            format!("modelId must be 1..={MAX_MODEL_ID_BYTES} bytes"),
        ));
    }
    if req.prompt.trim().is_empty() || req.prompt.len() > MAX_TEXT_BYTES {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            format!("prompt must be non-empty and <= {MAX_TEXT_BYTES} bytes"),
        ));
    }
    if req.original_output.len() > MAX_TEXT_BYTES {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_original_output",
            format!("originalOutput exceeds {MAX_TEXT_BYTES} bytes"),
        ));
    }
    let ideal_output = req
        .ideal_output
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    if let Some(ref ideal) = ideal_output
        && ideal.len() > MAX_TEXT_BYTES
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_ideal_output",
            format!("idealOutput exceeds {MAX_TEXT_BYTES} bytes"),
        ));
    }
    if rating == "corrected" && ideal_output.is_none() {
        return Err((
            StatusCode::BAD_REQUEST,
            "missing_ideal_output",
            "`idealOutput` is required when `rating` is `corrected`".to_owned(),
        ));
    }
    let metadata = req.metadata.unwrap_or_else(|| serde_json::json!({}));
    let metadata_json = serde_json::to_string(&metadata).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            "invalid_metadata",
            format!("metadata JSON encode failed: {e}"),
        )
    })?;
    if metadata_json.len() > MAX_METADATA_BYTES {
        return Err((
            StatusCode::BAD_REQUEST,
            "metadata_too_large",
            format!("metadata exceeds {MAX_METADATA_BYTES} bytes"),
        ));
    }

    let id = format!("fb_{}", &Uuid::new_v4().simple().to_string()[..16]);
    let created_at_unix_s = now_unix_s();
    let created_i64 = i64::try_from(created_at_unix_s).unwrap_or(0);

    let tags_json = serde_json::to_string(&tags).unwrap_or_else(|_| "[]".to_owned());
    let conn = open_db(db_path).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, "db_error", e))?;
    conn.execute(
        "INSERT INTO flywheel_feedback
         (id, source, rating, model_id, prompt, original_output, ideal_output, metadata_json,
          created_at_unix_s, status_code, latency_ms, score, tags_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        params![
            &id,
            &source,
            &rating,
            &model_id,
            &req.prompt,
            &req.original_output,
            &ideal_output,
            &metadata_json,
            created_i64,
            req.status_code.map(i64::from),
            req.latency_ms,
            req.score,
            &tags_json,
        ],
    )
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "db_insert_failed",
            format!("failed to persist feedback: {e}"),
        )
    })?;
    let summary =
        compute_summary(&conn).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, "db_error", e))?;

    Ok((
        FeedbackItem {
            id,
            source,
            rating,
            model_id,
            prompt: req.prompt,
            original_output: req.original_output,
            ideal_output,
            metadata,
            status_code: req.status_code,
            latency_ms: req.latency_ms,
            score: req.score,
            tags,
            created_at_unix_s,
        },
        summary,
    ))
}

#[allow(clippy::disallowed_methods)]
fn promote_feedback_at(
    db_path: &FsPath,
    out_dir: &FsPath,
    source_filter: Option<&str>,
    format: &str,
    max_items: usize,
) -> Result<PromoteFeedbackResponse, (StatusCode, &'static str, String)> {
    let conn = open_db(db_path).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, "db_error", e))?;
    let items = list_items_from_conn(&conn, source_filter, max_items.min(MAX_LIST_LIMIT))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, "db_error", e))?;

    let mut lines: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut skipped_duplicates = 0usize;

    for item in items {
        let row_json = match format {
            "dpo" => {
                if item.rating != "corrected" {
                    continue;
                }
                let Some(chosen) = item
                    .ideal_output
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let rejected = item.original_output.trim();
                if chosen == rejected {
                    continue;
                }
                let dedup_key = format!("dpo:{}\0{}", item.prompt.trim(), chosen);
                if !seen.insert(dedup_key) {
                    skipped_duplicates += 1;
                    continue;
                }
                serde_json::json!({
                    "prompt": item.prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                })
            }
            "asr" => {
                if item.source != "asr" {
                    continue;
                }
                let transcript = item
                    .ideal_output
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| item.original_output.trim());
                if transcript.is_empty() {
                    continue;
                }
                let audio = item
                    .metadata
                    .get("audioPath")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| item.prompt.trim());
                let dedup_key = format!("asr:{audio}\0{transcript}");
                if !seen.insert(dedup_key) {
                    skipped_duplicates += 1;
                    continue;
                }
                serde_json::json!({
                    "audio": audio,
                    "text": transcript,
                })
            }
            _ => {
                let target = match item.rating.as_str() {
                    "corrected" => item
                        .ideal_output
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                    "positive" => {
                        let t = item.original_output.trim();
                        (!t.is_empty()).then_some(t)
                    }
                    _ => None,
                };
                let Some(assistant_text) = target else {
                    continue;
                };
                let dedup_key = format!("sft:{}\0{assistant_text}", item.prompt.trim());
                if !seen.insert(dedup_key) {
                    skipped_duplicates += 1;
                    continue;
                }
                let mut messages = Vec::with_capacity(3);
                if let Some(sys) = item
                    .metadata
                    .get("systemPrompt")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    messages.push(serde_json::json!({ "role": "system", "content": sys }));
                }
                messages.push(serde_json::json!({ "role": "user", "content": item.prompt }));
                messages
                    .push(serde_json::json!({ "role": "assistant", "content": assistant_text }));
                serde_json::json!({ "messages": messages })
            }
        };
        if let Ok(line) = serde_json::to_string(&row_json) {
            lines.push(line);
        }
    }

    if lines.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "no_matching_feedback",
            format!(
                "no curated feedback items matched format `{format}`{}",
                source_filter.map_or_else(String::new, |s| format!(" and source `{s}`"))
            ),
        ));
    }

    std::fs::create_dir_all(out_dir).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            "io_error",
            format!("failed to create promote outDir: {e}"),
        )
    })?;
    let stem = source_filter.unwrap_or("all");
    let out_file = out_dir.join(format!("flywheel_{stem}_{format}.jsonl"));
    let mut full_body = lines.join("\n");
    full_body.push('\n');
    std::fs::write(&out_file, &full_body).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "io_error",
            format!("failed to write promoted dataset: {e}"),
        )
    })?;

    let sha256_digest = sha256_hex(full_body.as_bytes());
    let snapshot_id = format!("snap_{}", &sha256_digest[..16]);

    let inline_jsonl = if full_body.len() <= MAX_INLINE_PROMOTE_BYTES {
        full_body
    } else {
        let mut cut = MAX_INLINE_PROMOTE_BYTES;
        while cut > 0 && !full_body.is_char_boundary(cut) {
            cut -= 1;
        }
        full_body[..cut].to_owned()
    };

    Ok(PromoteFeedbackResponse {
        dataset_path: out_file.display().to_string(),
        format: format.to_owned(),
        exported_count: lines.len(),
        skipped_duplicates,
        inline_jsonl,
        sha256_digest,
        snapshot_id,
    })
}

/// `POST /v1/train/feedback`
pub async fn post_feedback(
    State(_state): State<TensaServerState>,
    Json(req): Json<CreateFeedbackRequest>,
) -> impl IntoResponse {
    let db_path = default_feedback_db_path();
    let res = tokio::task::spawn_blocking(move || insert_feedback_at(&db_path, req)).await;
    match res {
        Ok(Ok((item, summary))) => (
            StatusCode::OK,
            Json(serde_json::json!({ "item": item, "summary": summary })),
        )
            .into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg).into_response(),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_join",
            e.to_string(),
        )
        .into_response(),
    }
}

/// `GET /v1/train/feedback`
pub async fn list_feedback(
    State(_state): State<TensaServerState>,
    Query(q): Query<ListFeedbackQuery>,
) -> impl IntoResponse {
    if let Some(ref src) = q.source {
        let lower = src.trim().to_ascii_lowercase();
        if !VALID_SOURCES.contains(&lower.as_str()) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_source",
                format!("source must be one of {:?}", VALID_SOURCES),
            )
            .into_response();
        }
    }
    let rating_filter = match q.rating {
        Some(ref r) if !r.trim().is_empty() => match normalize_rating(r) {
            Some(norm) => Some(norm.to_owned()),
            None => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_rating",
                    "rating must be `positive`/`good`, `negative`/`bad`, or `corrected`/`edited`",
                )
                .into_response();
            }
        },
        _ => None,
    };
    let db_path = default_feedback_db_path();
    let source = q.source.map(|s| s.trim().to_ascii_lowercase());
    let model_f = q.model.map(|m| m.trim().to_ascii_lowercase());
    let tag_f = q.tag.map(|t| t.trim().to_ascii_lowercase());
    let kw_f = q.q.map(|s| s.trim().to_ascii_lowercase());
    let limit = q.limit.unwrap_or(100).clamp(1, MAX_LIST_LIMIT);
    let res = tokio::task::spawn_blocking(move || {
        let conn = open_db(&db_path)?;
        let items = list_items_from_conn(&conn, source.as_deref(), MAX_LIST_LIMIT)?
            .into_iter()
            .filter(|i| {
                model_f
                    .as_deref()
                    .is_none_or(|m| m.is_empty() || i.model_id.eq_ignore_ascii_case(m))
                    && rating_filter.as_deref().is_none_or(|r| i.rating == r)
                    && q.status_code.is_none_or(|sc| i.status_code == Some(sc))
                    && q.min_score
                        .is_none_or(|lo| i.score.is_some_and(|s| s >= lo))
                    && q.max_score
                        .is_none_or(|hi| i.score.is_some_and(|s| s <= hi))
                    && tag_f
                        .as_deref()
                        .is_none_or(|t| t.is_empty() || i.tags.iter().any(|x| x == t))
                    && kw_f.as_deref().is_none_or(|k| {
                        k.is_empty()
                            || i.prompt.to_ascii_lowercase().contains(k)
                            || i.original_output.to_ascii_lowercase().contains(k)
                            || i.ideal_output
                                .as_deref()
                                .is_some_and(|s| s.to_ascii_lowercase().contains(k))
                    })
            })
            .take(limit)
            .collect::<Vec<_>>();
        let summary = compute_summary(&conn)?;
        Ok::<_, String>((items, summary))
    })
    .await;
    match res {
        Ok(Ok((items, summary))) => (
            StatusCode::OK,
            Json(serde_json::json!({ "items": items, "summary": summary })),
        )
            .into_response(),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "db_error", e).into_response(),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_join",
            e.to_string(),
        )
        .into_response(),
    }
}

/// `DELETE /v1/train/feedback/{id}`
pub async fn delete_feedback(
    State(_state): State<TensaServerState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    if id.is_empty()
        || id.len() > 64
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return api_error(StatusCode::BAD_REQUEST, "invalid_id", "invalid feedback id")
            .into_response();
    }
    let db_path = default_feedback_db_path();
    let res = tokio::task::spawn_blocking(move || {
        let conn = open_db(&db_path)?;
        let deleted = conn
            .execute("DELETE FROM flywheel_feedback WHERE id = ?1", params![id])
            .map_err(|e| format!("delete failed: {e}"))?;
        let summary = compute_summary(&conn)?;
        Ok::<_, String>((deleted > 0, summary))
    })
    .await;
    match res {
        Ok(Ok((deleted, summary))) => (
            StatusCode::OK,
            Json(serde_json::json!({ "deleted": deleted, "summary": summary })),
        )
            .into_response(),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "db_error", e).into_response(),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_join",
            e.to_string(),
        )
        .into_response(),
    }
}

/// `POST /v1/train/feedback/promote`
pub async fn promote_feedback(
    State(state): State<TensaServerState>,
    Json(req): Json<PromoteFeedbackRequest>,
) -> impl IntoResponse {
    let source = match req.source {
        Some(ref s) if !s.trim().is_empty() => {
            let lower = s.trim().to_ascii_lowercase();
            if !VALID_SOURCES.contains(&lower.as_str()) {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_source",
                    format!("source must be one of {:?}", VALID_SOURCES),
                )
                .into_response();
            }
            Some(lower)
        }
        _ => None,
    };
    let format = req
        .format
        .as_deref()
        .unwrap_or("sft")
        .trim()
        .to_ascii_lowercase();
    if !matches!(format.as_str(), "sft" | "dpo" | "asr") {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_format",
            "format must be `sft`, `dpo`, or `asr`",
        )
        .into_response();
    }
    let out_roots: Vec<PathBuf> = crate::train_manager(&state)
        .config()
        .allowed_output_root
        .clone()
        .into_iter()
        .collect();
    let raw_out = req
        .out_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("./flywheel_curated")
        .to_owned();
    let max_items = req.max_items.unwrap_or(1000).clamp(1, 5000);
    let db_path = default_feedback_db_path();

    let res = tokio::task::spawn_blocking(move || {
        let safe_out = validate_scoped_path(
            PathBuf::from(&raw_out).as_path(),
            "outDir",
            &out_roots,
            false,
        )?;
        promote_feedback_at(&db_path, &safe_out, source.as_deref(), &format, max_items)
    })
    .await;

    match res {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg).into_response(),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_join",
            e.to_string(),
        )
        .into_response(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn test_should_record_summarize_dedup_and_promote_multimodal_feedback() {
        let td = tempfile::tempdir().expect("tempdir");
        let db = td.path().join("feedback.sqlite3");
        let out = td.path().join("out");

        let (chat_pos, sum1) = insert_feedback_at(
            &db,
            CreateFeedbackRequest {
                source: "chat".into(),
                rating: "positive".into(),
                model_id: "qwen4-instant".into(),
                prompt: "Classify invoice double charge".into(),
                original_output: r#"{"category":"billing","priority":"high"}"#.into(),
                ideal_output: None,
                metadata: Some(serde_json::json!({ "systemPrompt": "Return JSON." })),
                status_code: Some(200),
                latency_ms: Some(42.5),
                score: Some(0.95),
                tags: vec!["billing".into()],
            },
        )
        .expect("insert positive");
        assert_eq!(sum1.total, 1);
        assert_eq!(sum1.sft_ready, 1);
        assert_eq!(sum1.dpo_ready, 0);

        let (_chat_corr, sum2) = insert_feedback_at(
            &db,
            CreateFeedbackRequest {
                source: "chat".into(),
                rating: "corrected".into(),
                model_id: "qwen4-instant".into(),
                prompt: "Reset API token".into(),
                original_output: "Maybe contact support.".into(),
                ideal_output: Some(r#"{"category":"account","priority":"normal"}"#.into()),
                metadata: None,
                status_code: Some(200),
                latency_ms: Some(65.0),
                score: Some(0.35),
                tags: vec!["auth".into()],
            },
        )
        .expect("insert corrected");
        assert_eq!(sum2.sft_ready, 2);
        assert_eq!(sum2.dpo_ready, 1);

        let (_asr_corr, sum3) = insert_feedback_at(
            &db,
            CreateFeedbackRequest {
                source: "asr".into(),
                rating: "corrected".into(),
                model_id: "cohere-asr".into(),
                prompt: "/tmp/clip1.wav".into(),
                original_output: "tensa native rust".into(),
                ideal_output: Some("Tensa native Rust".into()),
                metadata: Some(serde_json::json!({ "audioPath": "/tmp/clip1.wav" })),
                status_code: None,
                latency_ms: None,
                score: None,
                tags: Vec::new(),
            },
        )
        .expect("insert asr");
        assert_eq!(sum3.asr, 1);

        let sft = promote_feedback_at(&db, &out, Some("chat"), "sft", 100).expect("promote sft");
        assert_eq!(sft.exported_count, 2);
        assert!(sft.inline_jsonl.contains("Return JSON."));
        assert_eq!(sft.sha256_digest.len(), 64);
        assert!(sft.snapshot_id.starts_with("snap_"));

        let dpo = promote_feedback_at(&db, &out, Some("chat"), "dpo", 100).expect("promote dpo");
        assert_eq!(dpo.exported_count, 1);
        assert!(dpo.inline_jsonl.contains("\"chosen\""));

        let asr = promote_feedback_at(&db, &out, Some("asr"), "asr", 100).expect("promote asr");
        assert_eq!(asr.exported_count, 1);
        assert!(asr.inline_jsonl.contains("/tmp/clip1.wav"));

        let conn = open_db(&db).expect("open");
        conn.execute(
            "DELETE FROM flywheel_feedback WHERE id = ?1",
            params![chat_pos.id],
        )
        .expect("delete");
        let after = compute_summary(&conn).expect("summary");
        assert_eq!(after.total, 2);
    }
}
