//! Traffic ingestion, filtering, inline curation, and immutable SHA-256 dataset snapshot
//! handlers for the Studio Phase 4 Flywheel.
#![forbid(unsafe_code)]

use std::collections::HashSet;

use axum::{
    Json,
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
};
use rusqlite::{Connection, OptionalExtension, params};
use uuid::Uuid;

use super::{
    CreateSnapshotRequest, DatasetSnapshot, FlywheelSampleSummary, IngestSampleRequest,
    ListSamplesQuery, SampleVerdict, SnapshotFormat, TrafficFeedbackRecord, UpdateSampleRequest,
};
use crate::{
    error::{
        MAX_ID_BYTES, MAX_LABEL_BYTES, MAX_METADATA_BYTES, MAX_TEXT_BYTES, StudioError,
        encode_bounded_json, now_unix_s, sha256_hex, validate_finite_range, validate_identifier,
        validate_non_empty_bounded, validate_optional_bounded, validate_tags,
    },
    store::StudioStore,
};

const MAX_LIST_LIMIT: usize = 500;
const MAX_SNAPSHOT_ITEMS: usize = 5_000;
const MAX_INLINE_SNAPSHOT_JSONL: usize = 512 * 1024;
const VALID_SOURCES: [&str; 6] = ["serve", "chat", "asr", "decide", "speech", "arena"];

fn parse_sample_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TrafficFeedbackRecord> {
    let status_i64: i64 = row.get(3)?;
    let verdict_str: String = row.get(6)?;
    let tags_str: String = row.get(7)?;
    let meta_str: String = row.get(11)?;
    let created_i64: i64 = row.get(12)?;
    let updated_i64: i64 = row.get(13)?;

    let verdict = SampleVerdict::parse_str(&verdict_str).unwrap_or(SampleVerdict::Good);
    let tags: Vec<String> = serde_json::from_str(&tags_str).unwrap_or_default();
    let metadata: serde_json::Value =
        serde_json::from_str(&meta_str).unwrap_or_else(|_| serde_json::json!({}));

    Ok(TrafficFeedbackRecord {
        id: row.get(0)?,
        source: row.get(1)?,
        model_id: row.get(2)?,
        status_code: u16::try_from(status_i64).unwrap_or(200),
        latency_ms: row.get(4)?,
        score: row.get(5)?,
        verdict,
        tags,
        prompt: row.get(8)?,
        original_output: row.get(9)?,
        ideal_output: row.get(10)?,
        metadata,
        created_at_unix_s: u64::try_from(created_i64).unwrap_or(0),
        updated_at_unix_s: u64::try_from(updated_i64).unwrap_or(0),
    })
}

fn load_all_samples(conn: &Connection) -> Result<Vec<TrafficFeedbackRecord>, StudioError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, source, model_id, status_code, latency_ms, score, verdict, tags_json,
                    prompt, original_output, ideal_output, metadata_json, created_at_unix_s,
                    updated_at_unix_s
             FROM flywheel_samples
             ORDER BY created_at_unix_s DESC, id DESC",
        )
        .map_err(|e| StudioError::internal("db_query_error", format!("prepare samples: {e}")))?;
    let rows = stmt
        .query_map([], parse_sample_row)
        .map_err(|e| StudioError::internal("db_query_error", format!("query samples: {e}")))?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| {
            StudioError::internal("db_decode_error", format!("decode sample: {e}"))
        })?);
    }
    Ok(out)
}

fn summarize_samples(items: &[TrafficFeedbackRecord]) -> FlywheelSampleSummary {
    let mut sum = FlywheelSampleSummary::default();
    let mut models = HashSet::new();
    for item in items {
        sum.total += 1;
        models.insert(item.model_id.clone());
        match item.verdict {
            SampleVerdict::Good => sum.good += 1,
            SampleVerdict::Bad => sum.bad += 1,
            SampleVerdict::Edited => sum.edited += 1,
        }
        if item.status_code >= 400 || item.score.is_some_and(|s| s < 0.5) {
            sum.low_score_or_error += 1;
        }
        let ideal = item
            .ideal_output
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if item.verdict == SampleVerdict::Good
            || (item.verdict == SampleVerdict::Edited && ideal.is_some())
        {
            sum.sft_ready += 1;
        }
        if item.verdict == SampleVerdict::Edited
            && let Some(chosen) = ideal
            && chosen != item.original_output.trim()
        {
            sum.dpo_ready += 1;
        }
    }
    let mut sorted_models: Vec<String> = models.into_iter().collect();
    sorted_models.sort();
    sum.models = sorted_models;
    sum
}

fn matches_filter(
    item: &TrafficFeedbackRecord,
    q: &ListSamplesQuery,
    parsed_verdict: Option<SampleVerdict>,
) -> bool {
    if let Some(ref m) = q.model
        && !m.trim().is_empty()
        && !item.model_id.eq_ignore_ascii_case(m.trim())
    {
        return false;
    }
    if let Some(ref src) = q.source
        && !src.trim().is_empty()
        && !item.source.eq_ignore_ascii_case(src.trim())
    {
        return false;
    }
    if let Some(v) = parsed_verdict
        && item.verdict != v
    {
        return false;
    }
    if let Some(sc) = q.status_code
        && item.status_code != sc
    {
        return false;
    }
    if let Some(min_s) = q.min_score
        && item.score.is_none_or(|s| s < min_s)
    {
        return false;
    }
    if let Some(max_s) = q.max_score
        && item.score.is_none_or(|s| s > max_s)
    {
        return false;
    }
    if let Some(min_l) = q.min_latency_ms
        && item.latency_ms < min_l
    {
        return false;
    }
    if let Some(max_l) = q.max_latency_ms
        && item.latency_ms > max_l
    {
        return false;
    }
    if let Some(ref tag) = q.tag {
        let t_low = tag.trim().to_ascii_lowercase();
        if !t_low.is_empty() && !item.tags.iter().any(|t| t == &t_low) {
            return false;
        }
    }
    if let Some(ref kw) = q.q {
        let needle = kw.trim().to_ascii_lowercase();
        if !needle.is_empty() {
            let hit = item.prompt.to_ascii_lowercase().contains(&needle)
                || item.original_output.to_ascii_lowercase().contains(&needle)
                || item
                    .ideal_output
                    .as_deref()
                    .is_some_and(|s| s.to_ascii_lowercase().contains(&needle))
                || item.tags.iter().any(|t| t.contains(&needle));
            if !hit {
                return false;
            }
        }
    }
    true
}

/// Inserts a validated traffic/feedback sample directly into SQLite (also reused by Arena DPO
/// preference vote export).
pub fn insert_sample_conn(
    conn: &Connection,
    req: IngestSampleRequest,
) -> Result<(TrafficFeedbackRecord, FlywheelSampleSummary), StudioError> {
    let source = req
        .source
        .as_deref()
        .unwrap_or("serve")
        .trim()
        .to_ascii_lowercase();
    if !VALID_SOURCES.contains(&source.as_str()) {
        return Err(StudioError::bad_request(
            "invalid_source",
            format!("source must be one of {VALID_SOURCES:?}"),
        ));
    }
    let model_id = validate_identifier(&req.model_id, "modelId", MAX_ID_BYTES)?;
    let status_code = req.status_code.unwrap_or(200);
    if !(100..=599).contains(&status_code) {
        return Err(StudioError::bad_request(
            "invalid_status_code",
            "statusCode must be in 100..=599",
        ));
    }
    let latency_ms =
        validate_finite_range(req.latency_ms.unwrap_or(0.0), "latencyMs", 0.0, 3_600_000.0)?;
    let score = match req.score {
        Some(s) => Some(validate_finite_range(s, "score", 0.0, 1.0)?),
        None => None,
    };
    let verdict = req.verdict.unwrap_or(SampleVerdict::Good);
    let tags = validate_tags(req.tags)?;
    let prompt = validate_non_empty_bounded(&req.prompt, "prompt", MAX_TEXT_BYTES)?;
    if req.original_output.contains('\0') || req.original_output.len() > MAX_TEXT_BYTES {
        return Err(StudioError::bad_request(
            "invalid_original_output",
            format!("originalOutput must be <= {MAX_TEXT_BYTES} bytes without NUL"),
        ));
    }
    let ideal_output = validate_optional_bounded(req.ideal_output, "idealOutput", MAX_TEXT_BYTES)?;
    if verdict == SampleVerdict::Edited && ideal_output.is_none() {
        return Err(StudioError::bad_request(
            "missing_ideal_output",
            "`idealOutput` is required when `verdict` is `edited`",
        ));
    }
    let metadata = req.metadata.unwrap_or_else(|| serde_json::json!({}));
    let metadata_json = encode_bounded_json(&metadata, "metadata", MAX_METADATA_BYTES)?;
    let tags_json = serde_json::to_string(&tags)
        .map_err(|e| StudioError::internal("encode_error", e.to_string()))?;

    let id = format!("fws_{}", &Uuid::new_v4().simple().to_string()[..16]);
    let now = now_unix_s();
    let now_i64 = i64::try_from(now).unwrap_or(0);

    conn.execute(
        "INSERT INTO flywheel_samples
         (id, source, model_id, status_code, latency_ms, score, verdict, tags_json, prompt,
          original_output, ideal_output, metadata_json, created_at_unix_s, updated_at_unix_s)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        params![
            &id,
            &source,
            &model_id,
            i64::from(status_code),
            latency_ms,
            score,
            verdict.as_str(),
            &tags_json,
            &prompt,
            &req.original_output,
            &ideal_output,
            &metadata_json,
            now_i64,
            now_i64,
        ],
    )
    .map_err(|e| StudioError::internal("db_insert_error", format!("insert sample: {e}")))?;

    let all = load_all_samples(conn)?;
    Ok((
        TrafficFeedbackRecord {
            id,
            source,
            model_id,
            status_code,
            latency_ms,
            score,
            verdict,
            tags,
            prompt,
            original_output: req.original_output,
            ideal_output,
            metadata,
            created_at_unix_s: now,
            updated_at_unix_s: now,
        },
        summarize_samples(&all),
    ))
}

fn build_snapshot_row(
    item: &TrafficFeedbackRecord,
    format: SnapshotFormat,
    seen: &mut HashSet<String>,
    skipped_duplicates: &mut usize,
) -> Option<serde_json::Value> {
    match format {
        SnapshotFormat::Dpo => {
            if item.verdict != SampleVerdict::Edited {
                return None;
            }
            let chosen = item
                .ideal_output
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())?;
            let rejected = item.original_output.trim();
            if chosen == rejected {
                return None;
            }
            let key = format!("dpo:{}\0{chosen}", item.prompt.trim());
            if !seen.insert(key) {
                *skipped_duplicates += 1;
                return None;
            }
            Some(
                serde_json::json!({ "prompt": item.prompt, "chosen": chosen, "rejected": rejected }),
            )
        }
        SnapshotFormat::Eval => {
            let expected = item
                .ideal_output
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    (item.verdict == SampleVerdict::Good && !item.original_output.trim().is_empty())
                        .then_some(item.original_output.trim())
                })?;
            let key = format!("eval:{}\0{expected}", item.prompt.trim());
            if !seen.insert(key) {
                *skipped_duplicates += 1;
                return None;
            }
            Some(serde_json::json!({
                "id": item.id,
                "prompt": item.prompt,
                "expected": expected,
                "baselineModel": item.model_id,
                "baselineOutput": item.original_output,
            }))
        }
        SnapshotFormat::Asr => {
            if item.source != "asr" {
                return None;
            }
            let text = item
                .ideal_output
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| item.original_output.trim());
            if text.is_empty() {
                return None;
            }
            let audio = item
                .metadata
                .get("audioPath")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| item.prompt.trim());
            let key = format!("asr:{audio}\0{text}");
            if !seen.insert(key) {
                *skipped_duplicates += 1;
                return None;
            }
            Some(serde_json::json!({ "audio": audio, "text": text }))
        }
        SnapshotFormat::Sft => {
            let target = match item.verdict {
                SampleVerdict::Edited => item
                    .ideal_output
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
                SampleVerdict::Good => {
                    let t = item.original_output.trim();
                    (!t.is_empty()).then_some(t)
                }
                SampleVerdict::Bad => None,
            }?;
            let key = format!("sft:{}\0{target}", item.prompt.trim());
            if !seen.insert(key) {
                *skipped_duplicates += 1;
                return None;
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
            messages.push(serde_json::json!({ "role": "assistant", "content": target }));
            Some(serde_json::json!({ "messages": messages }))
        }
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut cut = max_bytes;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    s[..cut].to_owned()
}

/// Curates filtered or explicitly selected samples into an immutable SHA-256 dataset snapshot.
pub fn create_snapshot_conn(
    conn: &Connection,
    req: CreateSnapshotRequest,
) -> Result<DatasetSnapshot, StudioError> {
    let name = validate_non_empty_bounded(&req.name, "name", MAX_LABEL_BYTES)?;
    if req.sample_ids.len() > MAX_SNAPSHOT_ITEMS {
        return Err(StudioError::bad_request(
            "too_many_samples",
            format!("sampleIds must contain <= {MAX_SNAPSHOT_ITEMS} items"),
        ));
    }
    let max_items = req.max_items.unwrap_or(1000).clamp(1, MAX_SNAPSHOT_ITEMS);
    let all = load_all_samples(conn)?;

    let selected: Vec<TrafficFeedbackRecord> = if !req.sample_ids.is_empty() {
        let wanted: HashSet<&str> = req.sample_ids.iter().map(String::as_str).collect();
        all.into_iter()
            .filter(|s| wanted.contains(s.id.as_str()))
            .take(max_items)
            .collect()
    } else if let Some(ref f) = req.filter {
        let parsed_v = match f.verdict {
            Some(ref v) if !v.trim().is_empty() => Some(SampleVerdict::parse_str(v)?),
            _ => None,
        };
        all.into_iter()
            .filter(|s| matches_filter(s, f, parsed_v))
            .take(max_items)
            .collect()
    } else {
        all.into_iter().take(max_items).collect()
    };

    let mut lines = Vec::new();
    let mut included_ids = Vec::new();
    let mut seen = HashSet::new();
    let mut skipped_duplicates = 0usize;
    for item in selected {
        if let Some(row_json) =
            build_snapshot_row(&item, req.format, &mut seen, &mut skipped_duplicates)
            && let Ok(line) = serde_json::to_string(&row_json)
        {
            lines.push(line);
            included_ids.push(item.id);
        }
    }
    if lines.is_empty() {
        return Err(StudioError::bad_request(
            "empty_snapshot",
            format!(
                "no samples matched format `{}` after curation",
                req.format.as_str()
            ),
        ));
    }

    let mut jsonl = lines.join("\n");
    jsonl.push('\n');
    let sha256_digest = sha256_hex(jsonl.as_bytes());
    let base_id = format!("snap_{}", &sha256_digest[..16]);
    let existing: Option<String> = conn
        .query_row(
            "SELECT id FROM flywheel_snapshots WHERE id = ?1",
            params![&base_id],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| StudioError::internal("db_query_error", format!("check snapshot: {e}")))?;
    let final_id = if existing.is_some() {
        format!(
            "snap_{}_{}",
            &sha256_digest[..12],
            &Uuid::new_v4().simple().to_string()[..6]
        )
    } else {
        base_id
    };

    let now = now_unix_s();
    let item_ids_json = serde_json::to_string(&included_ids)
        .map_err(|e| StudioError::internal("encode_error", e.to_string()))?;
    let filter_summary = req
        .filter
        .as_ref()
        .and_then(|f| serde_json::to_value(f).ok())
        .unwrap_or_else(|| serde_json::json!({ "explicitIds": !req.sample_ids.is_empty() }));
    let filter_summary_json = serde_json::to_string(&filter_summary)
        .map_err(|e| StudioError::internal("encode_error", e.to_string()))?;

    conn.execute(
        "INSERT INTO flywheel_snapshots
         (id, name, format, item_ids_json, record_count, skipped_duplicates, sha256_digest,
          jsonl_content, output_path, filter_summary_json, created_at_unix_s)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, NULL, ?9, ?10)",
        params![
            &final_id,
            &name,
            req.format.as_str(),
            &item_ids_json,
            i64::try_from(lines.len()).unwrap_or(0),
            i64::try_from(skipped_duplicates).unwrap_or(0),
            &sha256_digest,
            &jsonl,
            &filter_summary_json,
            i64::try_from(now).unwrap_or(0),
        ],
    )
    .map_err(|e| StudioError::internal("db_insert_error", format!("insert snapshot: {e}")))?;

    Ok(DatasetSnapshot {
        id: final_id,
        name,
        format: req.format,
        item_ids: included_ids,
        record_count: lines.len(),
        skipped_duplicates,
        sha256_digest,
        jsonl_preview: truncate_utf8(&jsonl, MAX_INLINE_SNAPSHOT_JSONL),
        filter_summary,
        created_at_unix_s: now,
    })
}

pub(crate) fn load_snapshots(conn: &Connection) -> Result<Vec<DatasetSnapshot>, StudioError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, name, format, item_ids_json, record_count, skipped_duplicates,
                    sha256_digest, jsonl_content, filter_summary_json, created_at_unix_s
             FROM flywheel_snapshots
             ORDER BY created_at_unix_s DESC, id DESC",
        )
        .map_err(|e| StudioError::internal("db_query_error", format!("prepare snapshots: {e}")))?;
    let rows = stmt
        .query_map([], |row| {
            let fmt_s: String = row.get(2)?;
            let ids_s: String = row.get(3)?;
            let rec_i: i64 = row.get(4)?;
            let skip_i: i64 = row.get(5)?;
            let jsonl: String = row.get(7)?;
            let filt_s: String = row.get(8)?;
            let created_i: i64 = row.get(9)?;
            Ok(DatasetSnapshot {
                id: row.get(0)?,
                name: row.get(1)?,
                format: SnapshotFormat::parse_str(&fmt_s).unwrap_or(SnapshotFormat::Sft),
                item_ids: serde_json::from_str(&ids_s).unwrap_or_default(),
                record_count: usize::try_from(rec_i).unwrap_or(0),
                skipped_duplicates: usize::try_from(skip_i).unwrap_or(0),
                sha256_digest: row.get(6)?,
                jsonl_preview: truncate_utf8(&jsonl, MAX_INLINE_SNAPSHOT_JSONL),
                filter_summary: serde_json::from_str(&filt_s)
                    .unwrap_or_else(|_| serde_json::json!({})),
                created_at_unix_s: u64::try_from(created_i).unwrap_or(0),
            })
        })
        .map_err(|e| StudioError::internal("db_query_error", format!("query snapshots: {e}")))?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| {
            StudioError::internal("db_decode_error", format!("decode snapshot: {e}"))
        })?);
    }
    Ok(out)
}

/// `POST /v1/studio/flywheel/samples`
pub async fn post_sample(
    State(store): State<StudioStore>,
    Json(req): Json<IngestSampleRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let (item, summary) = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        insert_sample_conn(&conn, req)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "item": item, "summary": summary })),
    ))
}

/// `GET /v1/studio/flywheel/samples`
pub async fn list_samples(
    State(store): State<StudioStore>,
    Query(q): Query<ListSamplesQuery>,
) -> Result<impl IntoResponse, StudioError> {
    let parsed_verdict = match q.verdict {
        Some(ref v) if !v.trim().is_empty() => Some(SampleVerdict::parse_str(v)?),
        _ => None,
    };
    let limit = q.limit.unwrap_or(100).clamp(1, MAX_LIST_LIMIT);
    let (items, summary) = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let all = load_all_samples(&conn)?;
        let summary = summarize_samples(&all);
        let filtered: Vec<TrafficFeedbackRecord> = all
            .into_iter()
            .filter(|s| matches_filter(s, &q, parsed_verdict))
            .take(limit)
            .collect();
        Ok::<_, StudioError>((filtered, summary))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((
        StatusCode::OK,
        Json(serde_json::json!({ "items": items, "summary": summary })),
    ))
}

/// `PATCH /v1/studio/flywheel/samples/{id}`
pub async fn patch_sample(
    State(store): State<StudioStore>,
    Path(id): Path<String>,
    Json(req): Json<UpdateSampleRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let safe_id = validate_identifier(&id, "id", MAX_ID_BYTES)?;
    let (item, summary) = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let mut current = conn
            .query_row(
                "SELECT id, source, model_id, status_code, latency_ms, score, verdict, tags_json,
                        prompt, original_output, ideal_output, metadata_json, created_at_unix_s,
                        updated_at_unix_s
                 FROM flywheel_samples WHERE id = ?1",
                params![&safe_id],
                parse_sample_row,
            )
            .optional()
            .map_err(|e| StudioError::internal("db_query_error", format!("fetch sample: {e}")))?
            .ok_or_else(|| {
                StudioError::not_found("sample_not_found", format!("sample `{safe_id}` not found"))
            })?;

        if let Some(ideal_raw) = req.ideal_output {
            current.ideal_output =
                validate_optional_bounded(Some(ideal_raw), "idealOutput", MAX_TEXT_BYTES)?;
            if req.verdict.is_none() && current.ideal_output.is_some() {
                current.verdict = SampleVerdict::Edited;
            }
        }
        if let Some(v) = req.verdict {
            current.verdict = v;
        }
        if current.verdict == SampleVerdict::Edited && current.ideal_output.is_none() {
            return Err(StudioError::bad_request(
                "missing_ideal_output",
                "`idealOutput` is required when `verdict` is `edited`",
            ));
        }
        if let Some(tags) = req.tags {
            current.tags = validate_tags(tags)?;
        }
        if let Some(score) = req.score {
            current.score = Some(validate_finite_range(score, "score", 0.0, 1.0)?);
        }
        let now = now_unix_s();
        current.updated_at_unix_s = now;
        let tags_json = serde_json::to_string(&current.tags)
            .map_err(|e| StudioError::internal("encode_error", e.to_string()))?;
        conn.execute(
            "UPDATE flywheel_samples
             SET verdict = ?1, ideal_output = ?2, tags_json = ?3, score = ?4, updated_at_unix_s = \
             ?5
             WHERE id = ?6",
            params![
                current.verdict.as_str(),
                &current.ideal_output,
                &tags_json,
                current.score,
                i64::try_from(now).unwrap_or(0),
                &safe_id,
            ],
        )
        .map_err(|e| StudioError::internal("db_update_error", format!("update sample: {e}")))?;
        let all = load_all_samples(&conn)?;
        Ok::<_, StudioError>((current, summarize_samples(&all)))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((
        StatusCode::OK,
        Json(serde_json::json!({ "item": item, "summary": summary })),
    ))
}

/// `DELETE /v1/studio/flywheel/samples/{id}`
pub async fn delete_sample(
    State(store): State<StudioStore>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, StudioError> {
    let safe_id = validate_identifier(&id, "id", MAX_ID_BYTES)?;
    let (deleted, summary) = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let n = conn
            .execute(
                "DELETE FROM flywheel_samples WHERE id = ?1",
                params![&safe_id],
            )
            .map_err(|e| StudioError::internal("db_delete_error", format!("delete sample: {e}")))?;
        let all = load_all_samples(&conn)?;
        Ok::<_, StudioError>((n > 0, summarize_samples(&all)))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((
        StatusCode::OK,
        Json(serde_json::json!({ "deleted": deleted, "summary": summary })),
    ))
}

/// `POST /v1/studio/flywheel/snapshots`
pub async fn post_snapshot(
    State(store): State<StudioStore>,
    Json(req): Json<CreateSnapshotRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let snap = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        create_snapshot_conn(&conn, req)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((StatusCode::CREATED, Json(snap)))
}

/// `GET /v1/studio/flywheel/snapshots`
pub async fn list_snapshots(
    State(store): State<StudioStore>,
) -> Result<impl IntoResponse, StudioError> {
    let snapshots = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        load_snapshots(&conn)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((
        StatusCode::OK,
        Json(serde_json::json!({ "snapshots": snapshots })),
    ))
}
