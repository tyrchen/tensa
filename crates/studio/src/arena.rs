//! Multi-Model Eval Diff & Side-by-Side Arena Workbench (`crates/studio/src/arena.rs`).
//!
//! Compares 2+ candidate models/adapters/artifacts against the same prompt/eval suite, computes
//! deterministic word-level diffs, win/tie/loss summaries, regression detection, and supports
//! human preference voting that feeds directly back into Flywheel DPO preference pairs.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    error::{
        MAX_AUDIT_REASON_BYTES, MAX_ID_BYTES, MAX_LABEL_BYTES, MAX_TEXT_BYTES, StudioError,
        now_unix_s, validate_finite_range, validate_identifier, validate_non_empty_bounded,
        validate_optional_bounded,
    },
    flywheel::{
        CreateSnapshotRequest, IngestSampleRequest, SampleVerdict, SnapshotFormat,
        create_snapshot_conn, insert_sample_conn,
    },
    store::StudioStore,
};

const MAX_CANDIDATE_MODELS: usize = 4;
const MAX_ARENA_CASES: usize = 200;
const SCORE_TIE_EPS: f64 = 1e-6;
const MAX_DIFF_TOKENS: usize = 256;

/// Comparison outcome of a candidate vs baseline on one sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonOutcome {
    /// Candidate scored higher than baseline.
    Win,
    /// Candidate and baseline tied within epsilon.
    Tie,
    /// Candidate scored lower than baseline.
    Loss,
}

/// Human preference vote choice on a side-by-side comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoteWinner {
    /// Human preferred the baseline output.
    Baseline,
    /// Human preferred the candidate output.
    Candidate,
    /// Human marked both outputs as equivalent.
    Tie,
}

impl VoteWinner {
    /// Canonical lowercase storage string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Candidate => "candidate",
            Self::Tie => "tie",
        }
    }

    /// Parses vote winner string.
    pub fn parse_str(raw: &str) -> Result<Self, StudioError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "baseline" => Ok(Self::Baseline),
            "candidate" => Ok(Self::Candidate),
            "tie" => Ok(Self::Tie),
            other => Err(StudioError::bad_request(
                "invalid_winner",
                format!("unsupported winner `{other}`; expected `baseline`, `candidate`, or `tie`"),
            )),
        }
    }
}

/// Word-level diff hunk category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffSegmentKind {
    /// Unchanged segment shared by baseline and candidate.
    Same,
    /// Segment present only in baseline.
    Removed,
    /// Segment present only in candidate.
    Added,
}

/// One coalesced word-level diff hunk between baseline and candidate outputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiffSegment {
    /// Diff classification.
    pub kind: DiffSegmentKind,
    /// Segment text.
    pub text: String,
}

/// Per-model output & measured metrics for one evaluation case.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelOutputMetrics {
    /// Generated response text.
    pub output: String,
    /// Normalized task quality score (`0.0..=1.0`).
    pub score: f64,
    /// End-to-end latency in milliseconds.
    pub latency_ms: f64,
    /// Generation throughput in tokens/sec.
    pub tokens_per_sec: f64,
}

/// Single prompt case input for `POST /v1/studio/arena/runs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ArenaCaseInput {
    /// Case identifier (unique within the run).
    pub case_id: String,
    /// Evaluation prompt.
    pub prompt: String,
    /// Optional reference / expected answer.
    #[serde(default)]
    pub expected: Option<String>,
    /// Baseline model output and metrics.
    pub baseline: ModelOutputMetrics,
    /// Candidate model outputs keyed by candidate model ID.
    pub candidates: BTreeMap<String, ModelOutputMetrics>,
}

/// Request payload for `POST /v1/studio/arena/runs`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateArenaRunRequest {
    /// Human-readable arena evaluation name.
    pub name: String,
    /// Baseline model/adapter/artifact identifier.
    pub baseline_model: String,
    /// 1..=4 candidate model/adapter/artifact identifiers to compare against baseline.
    pub candidate_models: Vec<String>,
    /// 1..=200 evaluation cases with baseline + candidate outputs.
    pub cases: Vec<ArenaCaseInput>,
    /// Minimum score drop (`baseline - candidate >= threshold`) flagged as regression.
    /// Defaults to `0.05`.
    #[serde(default)]
    pub regression_threshold: Option<f64>,
}

/// Per-candidate comparison result for one evaluation case.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateCaseComparison {
    /// Candidate model identifier.
    pub candidate_model: String,
    /// Candidate output & raw metrics.
    pub metrics: ModelOutputMetrics,
    /// `candidate.score - baseline.score`.
    pub score_delta: f64,
    /// `candidate.latency_ms - baseline.latency_ms` (negative is faster).
    pub latency_delta_ms: f64,
    /// `candidate.tokens_per_sec - baseline.tokens_per_sec` (positive is faster).
    pub tok_per_sec_delta: f64,
    /// Win / tie / loss verdict.
    pub outcome: ComparisonOutcome,
    /// True when candidate regressed beyond `regression_threshold` vs baseline.
    pub is_regression: bool,
    /// Word-level side-by-side diff hunks against baseline output.
    pub diff: Vec<DiffSegment>,
}

/// Evaluated case stored in an arena run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArenaCaseResult {
    /// Case identifier.
    pub case_id: String,
    /// Evaluation prompt.
    pub prompt: String,
    /// Optional reference / expected answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<String>,
    /// Baseline output & metrics.
    pub baseline: ModelOutputMetrics,
    /// Comparisons for each candidate model.
    pub comparisons: Vec<CandidateCaseComparison>,
}

/// Aggregate win/tie/loss and regression summary for one candidate vs baseline.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelComparisonSummary {
    /// Candidate model identifier.
    pub candidate_model: String,
    /// Total evaluated cases.
    pub total_cases: usize,
    /// Candidate wins.
    pub wins: usize,
    /// Ties.
    pub ties: usize,
    /// Candidate losses.
    pub losses: usize,
    /// Win rate (`wins / total_cases`).
    pub win_rate: f64,
    /// Mean baseline score.
    pub avg_baseline_score: f64,
    /// Mean candidate score.
    pub avg_candidate_score: f64,
    /// Mean `candidate - baseline` score delta.
    pub avg_score_delta: f64,
    /// Mean latency delta in milliseconds.
    pub avg_latency_delta_ms: f64,
    /// Mean tokens/sec delta.
    pub avg_tok_per_sec_delta: f64,
    /// Number of regressed cases.
    pub regression_count: usize,
    /// Case IDs where candidate regressed vs baseline.
    pub regressed_case_ids: Vec<String>,
}

/// Human preference vote recorded on an arena case.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArenaVoteRecord {
    /// Unique vote identifier (`vote_<hex>`).
    pub id: String,
    /// Arena run identifier.
    pub run_id: String,
    /// Case identifier.
    pub case_id: String,
    /// Candidate model compared against baseline.
    pub candidate_model: String,
    /// Human preference (`baseline`, `candidate`, `tie`).
    pub winner: VoteWinner,
    /// Optional reviewer notes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    /// Flywheel sample ID if exported directly into DPO feedback store.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exported_sample_id: Option<String>,
    /// Timestamp (Unix seconds).
    pub created_at_unix_s: u64,
}

/// Full persisted multi-model arena evaluation run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArenaRunRecord {
    /// Unique run identifier (`arena_<hex>`).
    pub run_id: String,
    /// Human-readable run title.
    pub name: String,
    /// Baseline model ID.
    pub baseline_model: String,
    /// Candidate model IDs.
    pub candidate_models: Vec<String>,
    /// Regression threshold (`baseline - candidate >= threshold`).
    pub regression_threshold: f64,
    /// Aggregate summary per candidate model.
    pub summaries: Vec<ModelComparisonSummary>,
    /// Detailed per-case comparisons and diffs.
    pub cases: Vec<ArenaCaseResult>,
    /// Human preference votes recorded on this run.
    pub votes: Vec<ArenaVoteRecord>,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_s: u64,
}

/// Compact summary row returned by `GET /v1/studio/arena/runs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArenaRunListItem {
    /// Unique run identifier.
    pub run_id: String,
    /// Run title.
    pub name: String,
    /// Baseline model ID.
    pub baseline_model: String,
    /// Candidate model IDs.
    pub candidate_models: Vec<String>,
    /// Number of cases.
    pub case_count: usize,
    /// Number of recorded human votes.
    pub vote_count: usize,
    /// Per-candidate win/tie/loss & regression summaries.
    pub summaries: Vec<ModelComparisonSummary>,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_s: u64,
}

/// Request payload for `POST /v1/studio/arena/runs/{id}/vote`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CastArenaVoteRequest {
    /// Case ID being judged.
    pub case_id: String,
    /// Candidate model compared against baseline.
    pub candidate_model: String,
    /// Preferred side (`baseline`, `candidate`, `tie`).
    pub winner: VoteWinner,
    /// Optional reviewer notes.
    #[serde(default)]
    pub notes: Option<String>,
    /// When `true` and `winner != tie`, also writes a DPO preference pair into Flywheel samples.
    #[serde(default)]
    pub export_to_flywheel_dpo: bool,
}

/// Request payload for `POST /v1/studio/arena/runs/{id}/export-dpo`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExportArenaDpoRequest {
    /// Optional snapshot name (defaults to `arena-<run_id>-dpo`).
    #[serde(default)]
    pub snapshot_name: Option<String>,
    /// When `true`, also include automated score win/loss pairs in addition to human votes.
    #[serde(default)]
    pub include_scored_pairs: bool,
}

/// Computes a deterministic coalesced word-level diff between `baseline` and `candidate`.
#[must_use]
pub fn compute_word_diff(baseline: &str, candidate: &str) -> Vec<DiffSegment> {
    let a: Vec<&str> = baseline.split_whitespace().take(MAX_DIFF_TOKENS).collect();
    let b: Vec<&str> = candidate.split_whitespace().take(MAX_DIFF_TOKENS).collect();
    let n = a.len();
    let m = b.len();

    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut segments: Vec<DiffSegment> = Vec::new();
    let mut push_tok = |kind: DiffSegmentKind, tok: &str| {
        if let Some(last) = segments.last_mut()
            && last.kind == kind
        {
            last.text.push(' ');
            last.text.push_str(tok);
            return;
        }
        segments.push(DiffSegment {
            kind,
            text: tok.to_owned(),
        });
    };

    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if a[i] == b[j] {
            push_tok(DiffSegmentKind::Same, a[i]);
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            push_tok(DiffSegmentKind::Removed, a[i]);
            i += 1;
        } else {
            push_tok(DiffSegmentKind::Added, b[j]);
            j += 1;
        }
    }
    while i < n {
        push_tok(DiffSegmentKind::Removed, a[i]);
        i += 1;
    }
    while j < m {
        push_tok(DiffSegmentKind::Added, b[j]);
        j += 1;
    }
    segments
}

fn validate_metrics(
    m: &ModelOutputMetrics,
    label: &str,
) -> Result<ModelOutputMetrics, StudioError> {
    if m.output.contains('\0') || m.output.len() > MAX_TEXT_BYTES {
        return Err(StudioError::bad_request(
            "invalid_output",
            format!("{label}.output exceeds {MAX_TEXT_BYTES} bytes or contains NUL"),
        ));
    }
    let score = validate_finite_range(m.score, &format!("{label}.score"), 0.0, 1.0)?;
    let latency_ms = validate_finite_range(
        m.latency_ms,
        &format!("{label}.latencyMs"),
        0.0,
        3_600_000.0,
    )?;
    let tokens_per_sec = validate_finite_range(
        m.tokens_per_sec,
        &format!("{label}.tokensPerSec"),
        0.0,
        1_000_000.0,
    )?;
    Ok(ModelOutputMetrics {
        output: m.output.clone(),
        score,
        latency_ms,
        tokens_per_sec,
    })
}

fn load_votes_for_run(
    conn: &Connection,
    run_id: &str,
) -> Result<Vec<ArenaVoteRecord>, StudioError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, run_id, case_id, candidate_model, winner, notes, exported_sample_id,
                    created_at_unix_s
             FROM arena_votes
             WHERE run_id = ?1
             ORDER BY created_at_unix_s DESC, id DESC",
        )
        .map_err(|e| StudioError::internal("db_query_error", format!("prepare votes: {e}")))?;
    let rows = stmt
        .query_map(params![run_id], |row| {
            let winner_s: String = row.get(4)?;
            let created_i: i64 = row.get(7)?;
            Ok(ArenaVoteRecord {
                id: row.get(0)?,
                run_id: row.get(1)?,
                case_id: row.get(2)?,
                candidate_model: row.get(3)?,
                winner: VoteWinner::parse_str(&winner_s).unwrap_or(VoteWinner::Tie),
                notes: row.get(5)?,
                exported_sample_id: row.get(6)?,
                created_at_unix_s: u64::try_from(created_i).unwrap_or(0),
            })
        })
        .map_err(|e| StudioError::internal("db_query_error", format!("query votes: {e}")))?;
    let mut out = Vec::new();
    for r in rows {
        out.push(
            r.map_err(|e| StudioError::internal("db_decode_error", format!("decode vote: {e}")))?,
        );
    }
    Ok(out)
}

fn load_arena_run(conn: &Connection, run_id: &str) -> Result<ArenaRunRecord, StudioError> {
    let payload_json: String = conn
        .query_row(
            "SELECT payload_json FROM arena_runs WHERE run_id = ?1",
            params![run_id],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| StudioError::internal("db_query_error", format!("load arena run: {e}")))?
        .ok_or_else(|| {
            StudioError::not_found(
                "arena_run_not_found",
                format!("arena run `{run_id}` not found"),
            )
        })?;
    let mut run: ArenaRunRecord = serde_json::from_str(&payload_json)
        .map_err(|e| StudioError::internal("db_decode_error", format!("decode arena run: {e}")))?;
    run.votes = load_votes_for_run(conn, run_id)?;
    Ok(run)
}

/// `POST /v1/studio/arena/runs`
pub async fn post_arena_run(
    State(store): State<StudioStore>,
    Json(req): Json<CreateArenaRunRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let name = validate_non_empty_bounded(&req.name, "name", MAX_LABEL_BYTES)?;
    let baseline_model = validate_identifier(&req.baseline_model, "baselineModel", MAX_ID_BYTES)?;
    if req.candidate_models.is_empty() || req.candidate_models.len() > MAX_CANDIDATE_MODELS {
        return Err(StudioError::bad_request(
            "invalid_candidates",
            format!("candidateModels must contain 1..={MAX_CANDIDATE_MODELS} models"),
        ));
    }
    let mut candidate_models = Vec::with_capacity(req.candidate_models.len());
    let mut seen_models = HashSet::new();
    seen_models.insert(baseline_model.clone());
    for raw_c in &req.candidate_models {
        let cm = validate_identifier(raw_c, "candidateModel", MAX_ID_BYTES)?;
        if !seen_models.insert(cm.clone()) {
            return Err(StudioError::bad_request(
                "duplicate_model",
                format!("duplicate or baseline-matching model `{cm}` in candidateModels"),
            ));
        }
        candidate_models.push(cm);
    }
    if req.cases.is_empty() || req.cases.len() > MAX_ARENA_CASES {
        return Err(StudioError::bad_request(
            "invalid_cases",
            format!("cases must contain 1..={MAX_ARENA_CASES} items"),
        ));
    }
    let regression_threshold = validate_finite_range(
        req.regression_threshold.unwrap_or(0.05),
        "regressionThreshold",
        0.0,
        1.0,
    )?;

    let mut seen_case_ids = HashSet::new();
    let mut evaluated_cases = Vec::with_capacity(req.cases.len());

    #[derive(Default)]
    struct Acc {
        wins: usize,
        ties: usize,
        losses: usize,
        base_score_sum: f64,
        cand_score_sum: f64,
        lat_delta_sum: f64,
        tps_delta_sum: f64,
        regressed_ids: Vec<String>,
    }
    let mut accum: HashMap<String, Acc> = candidate_models
        .iter()
        .map(|m| (m.clone(), Acc::default()))
        .collect();

    for c in &req.cases {
        let case_id = validate_identifier(&c.case_id, "caseId", MAX_ID_BYTES)?;
        if !seen_case_ids.insert(case_id.clone()) {
            return Err(StudioError::bad_request(
                "duplicate_case_id",
                format!("duplicate caseId `{case_id}`"),
            ));
        }
        let prompt = validate_non_empty_bounded(&c.prompt, "case.prompt", MAX_TEXT_BYTES)?;
        let expected =
            validate_optional_bounded(c.expected.clone(), "case.expected", MAX_TEXT_BYTES)?;
        let baseline = validate_metrics(&c.baseline, "case.baseline")?;

        let mut comparisons = Vec::with_capacity(candidate_models.len());
        for cm in &candidate_models {
            let raw_cand = c.candidates.get(cm).ok_or_else(|| {
                StudioError::bad_request(
                    "missing_candidate_output",
                    format!("case `{case_id}` missing output for candidate `{cm}`"),
                )
            })?;
            let cand = validate_metrics(raw_cand, &format!("case.candidates.{cm}"))?;
            let score_delta = cand.score - baseline.score;
            let latency_delta_ms = cand.latency_ms - baseline.latency_ms;
            let tok_per_sec_delta = cand.tokens_per_sec - baseline.tokens_per_sec;
            let outcome = if score_delta > SCORE_TIE_EPS {
                ComparisonOutcome::Win
            } else if score_delta < -SCORE_TIE_EPS {
                ComparisonOutcome::Loss
            } else {
                ComparisonOutcome::Tie
            };
            let is_regression = (baseline.score - cand.score) + SCORE_TIE_EPS
                >= regression_threshold
                && baseline.score > cand.score + SCORE_TIE_EPS;
            let diff = compute_word_diff(&baseline.output, &cand.output);

            if let Some(a) = accum.get_mut(cm) {
                match outcome {
                    ComparisonOutcome::Win => a.wins += 1,
                    ComparisonOutcome::Tie => a.ties += 1,
                    ComparisonOutcome::Loss => a.losses += 1,
                }
                a.base_score_sum += baseline.score;
                a.cand_score_sum += cand.score;
                a.lat_delta_sum += latency_delta_ms;
                a.tps_delta_sum += tok_per_sec_delta;
                if is_regression {
                    a.regressed_ids.push(case_id.clone());
                }
            }

            comparisons.push(CandidateCaseComparison {
                candidate_model: cm.clone(),
                metrics: cand,
                score_delta,
                latency_delta_ms,
                tok_per_sec_delta,
                outcome,
                is_regression,
                diff,
            });
        }

        evaluated_cases.push(ArenaCaseResult {
            case_id,
            prompt,
            expected,
            baseline,
            comparisons,
        });
    }

    let n_cases = evaluated_cases.len().max(1) as f64;
    let summaries: Vec<ModelComparisonSummary> = candidate_models
        .iter()
        .map(|cm| {
            let a = accum.remove(cm).unwrap_or_default();
            ModelComparisonSummary {
                candidate_model: cm.clone(),
                total_cases: evaluated_cases.len(),
                wins: a.wins,
                ties: a.ties,
                losses: a.losses,
                win_rate: a.wins as f64 / n_cases,
                avg_baseline_score: a.base_score_sum / n_cases,
                avg_candidate_score: a.cand_score_sum / n_cases,
                avg_score_delta: (a.cand_score_sum - a.base_score_sum) / n_cases,
                avg_latency_delta_ms: a.lat_delta_sum / n_cases,
                avg_tok_per_sec_delta: a.tps_delta_sum / n_cases,
                regression_count: a.regressed_ids.len(),
                regressed_case_ids: a.regressed_ids,
            }
        })
        .collect();

    let run_id = format!("arena_{}", &Uuid::new_v4().simple().to_string()[..12]);
    let now = now_unix_s();
    let run = ArenaRunRecord {
        run_id: run_id.clone(),
        name: name.clone(),
        baseline_model: baseline_model.clone(),
        candidate_models: candidate_models.clone(),
        regression_threshold,
        summaries,
        cases: evaluated_cases,
        votes: Vec::new(),
        created_at_unix_s: now,
    };

    let saved = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let cand_json = serde_json::to_string(&candidate_models)
            .map_err(|e| StudioError::internal("encode_error", e.to_string()))?;
        let payload_json = serde_json::to_string(&run)
            .map_err(|e| StudioError::internal("encode_error", e.to_string()))?;
        conn.execute(
            "INSERT INTO arena_runs
             (run_id, name, baseline_model, candidate_models_json, regression_threshold,
              payload_json, created_at_unix_s)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                &run_id,
                &name,
                &baseline_model,
                &cand_json,
                regression_threshold,
                &payload_json,
                i64::try_from(now).unwrap_or(0),
            ],
        )
        .map_err(|e| StudioError::internal("db_insert_error", format!("insert arena run: {e}")))?;
        Ok::<_, StudioError>(run)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    Ok((StatusCode::CREATED, Json(saved)))
}

/// `GET /v1/studio/arena/runs`
pub async fn list_arena_runs(
    State(store): State<StudioStore>,
) -> Result<impl IntoResponse, StudioError> {
    let runs = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT run_id, payload_json
                 FROM arena_runs
                 ORDER BY created_at_unix_s DESC, run_id DESC
                 LIMIT 100",
            )
            .map_err(|e| StudioError::internal("db_query_error", format!("prepare runs: {e}")))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|e| StudioError::internal("db_query_error", format!("query runs: {e}")))?;
        let mut items = Vec::new();
        for r in rows {
            let (run_id, payload) = r.map_err(|e| {
                StudioError::internal("db_decode_error", format!("decode row: {e}"))
            })?;
            if let Ok(run) = serde_json::from_str::<ArenaRunRecord>(&payload) {
                let votes = load_votes_for_run(&conn, &run_id)?;
                items.push(ArenaRunListItem {
                    run_id: run.run_id,
                    name: run.name,
                    baseline_model: run.baseline_model,
                    candidate_models: run.candidate_models,
                    case_count: run.cases.len(),
                    vote_count: votes.len(),
                    summaries: run.summaries,
                    created_at_unix_s: run.created_at_unix_s,
                });
            }
        }
        Ok::<_, StudioError>(items)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((StatusCode::OK, Json(serde_json::json!({ "runs": runs }))))
}

/// `GET /v1/studio/arena/runs/{id}`
pub async fn get_arena_run(
    State(store): State<StudioStore>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, StudioError> {
    let run_id = validate_identifier(&id, "runId", MAX_ID_BYTES)?;
    let run = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        load_arena_run(&conn, &run_id)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((StatusCode::OK, Json(run)))
}

/// `POST /v1/studio/arena/runs/{id}/vote`
pub async fn post_arena_vote(
    State(store): State<StudioStore>,
    Path(id): Path<String>,
    Json(req): Json<CastArenaVoteRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let run_id = validate_identifier(&id, "runId", MAX_ID_BYTES)?;
    let case_id = validate_identifier(&req.case_id, "caseId", MAX_ID_BYTES)?;
    let candidate_model =
        validate_identifier(&req.candidate_model, "candidateModel", MAX_ID_BYTES)?;
    let notes = validate_optional_bounded(req.notes, "notes", MAX_AUDIT_REASON_BYTES)?;

    let vote = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let run = load_arena_run(&conn, &run_id)?;
        let case = run
            .cases
            .iter()
            .find(|c| c.case_id == case_id)
            .ok_or_else(|| {
                StudioError::not_found(
                    "case_not_found",
                    format!("case `{case_id}` not found in arena run `{run_id}`"),
                )
            })?;
        let comp = case
            .comparisons
            .iter()
            .find(|cmp| cmp.candidate_model == candidate_model)
            .ok_or_else(|| {
                StudioError::not_found(
                    "candidate_not_found",
                    format!("candidate `{candidate_model}` not found in arena run `{run_id}`"),
                )
            })?;

        let mut exported_sample_id = None;
        if req.export_to_flywheel_dpo && req.winner != VoteWinner::Tie {
            let (chosen, rejected, winner_model) = match req.winner {
                VoteWinner::Candidate => (
                    comp.metrics.output.clone(),
                    case.baseline.output.clone(),
                    candidate_model.clone(),
                ),
                VoteWinner::Baseline => (
                    case.baseline.output.clone(),
                    comp.metrics.output.clone(),
                    run.baseline_model.clone(),
                ),
                VoteWinner::Tie => unreachable!(),
            };
            if chosen.trim() != rejected.trim() && !chosen.trim().is_empty() {
                let (sample, _) = insert_sample_conn(
                    &conn,
                    IngestSampleRequest {
                        source: Some("arena".to_owned()),
                        model_id: winner_model,
                        status_code: Some(200),
                        latency_ms: Some(comp.metrics.latency_ms),
                        score: Some(comp.metrics.score),
                        verdict: Some(SampleVerdict::Edited),
                        tags: vec!["arena-vote".to_owned(), "dpo-pair".to_owned()],
                        prompt: case.prompt.clone(),
                        original_output: rejected,
                        ideal_output: Some(chosen),
                        metadata: Some(serde_json::json!({
                            "arenaRunId": run_id,
                            "caseId": case_id,
                            "baselineModel": run.baseline_model,
                            "candidateModel": candidate_model,
                            "winner": req.winner.as_str(),
                        })),
                    },
                )?;
                exported_sample_id = Some(sample.id);
            }
        }

        let vote_id = format!("vote_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let now = now_unix_s();
        conn.execute(
            "INSERT INTO arena_votes
             (id, run_id, case_id, candidate_model, winner, notes, exported_sample_id,
              created_at_unix_s)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                &vote_id,
                &run_id,
                &case_id,
                &candidate_model,
                req.winner.as_str(),
                &notes,
                &exported_sample_id,
                i64::try_from(now).unwrap_or(0),
            ],
        )
        .map_err(|e| StudioError::internal("db_insert_error", format!("insert vote: {e}")))?;

        Ok::<_, StudioError>(ArenaVoteRecord {
            id: vote_id,
            run_id,
            case_id,
            candidate_model,
            winner: req.winner,
            notes,
            exported_sample_id,
            created_at_unix_s: now,
        })
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "vote": vote })),
    ))
}

/// `POST /v1/studio/arena/runs/{id}/export-dpo`
pub async fn post_export_arena_dpo(
    State(store): State<StudioStore>,
    Path(id): Path<String>,
    Json(req): Json<ExportArenaDpoRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let run_id = validate_identifier(&id, "runId", MAX_ID_BYTES)?;
    let snapshot_name =
        validate_optional_bounded(req.snapshot_name, "snapshotName", MAX_LABEL_BYTES)?
            .unwrap_or_else(|| format!("{run_id}-dpo"));

    let (snapshot, created_samples) = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let run = load_arena_run(&conn, &run_id)?;
        let mut sample_ids = Vec::new();
        let mut newly_created = 0usize;

        for vote in &run.votes {
            if let Some(ref existing_sid) = vote.exported_sample_id {
                sample_ids.push(existing_sid.clone());
                continue;
            }
            if vote.winner == VoteWinner::Tie {
                continue;
            }
            let Some(case) = run.cases.iter().find(|c| c.case_id == vote.case_id) else {
                continue;
            };
            let Some(comp) = case
                .comparisons
                .iter()
                .find(|cmp| cmp.candidate_model == vote.candidate_model)
            else {
                continue;
            };
            let (chosen, rejected, winner_model) = match vote.winner {
                VoteWinner::Candidate => (
                    comp.metrics.output.clone(),
                    case.baseline.output.clone(),
                    vote.candidate_model.clone(),
                ),
                VoteWinner::Baseline => (
                    case.baseline.output.clone(),
                    comp.metrics.output.clone(),
                    run.baseline_model.clone(),
                ),
                VoteWinner::Tie => continue,
            };
            if chosen.trim() == rejected.trim() || chosen.trim().is_empty() {
                continue;
            }
            let (sample, _) = insert_sample_conn(
                &conn,
                IngestSampleRequest {
                    source: Some("arena".to_owned()),
                    model_id: winner_model,
                    status_code: Some(200),
                    latency_ms: Some(comp.metrics.latency_ms),
                    score: Some(comp.metrics.score),
                    verdict: Some(SampleVerdict::Edited),
                    tags: vec!["arena-vote".to_owned(), "dpo-pair".to_owned()],
                    prompt: case.prompt.clone(),
                    original_output: rejected,
                    ideal_output: Some(chosen),
                    metadata: Some(serde_json::json!({
                        "arenaRunId": run.run_id,
                        "caseId": case.case_id,
                        "voteId": vote.id,
                    })),
                },
            )?;
            sample_ids.push(sample.id);
            newly_created += 1;
        }

        if sample_ids.is_empty() && req.include_scored_pairs {
            for case in &run.cases {
                for comp in &case.comparisons {
                    if comp.outcome == ComparisonOutcome::Tie {
                        continue;
                    }
                    let (chosen, rejected, winner_model) = match comp.outcome {
                        ComparisonOutcome::Win => (
                            comp.metrics.output.clone(),
                            case.baseline.output.clone(),
                            comp.candidate_model.clone(),
                        ),
                        ComparisonOutcome::Loss => (
                            case.baseline.output.clone(),
                            comp.metrics.output.clone(),
                            run.baseline_model.clone(),
                        ),
                        ComparisonOutcome::Tie => continue,
                    };
                    if chosen.trim() == rejected.trim() || chosen.trim().is_empty() {
                        continue;
                    }
                    let (sample, _) = insert_sample_conn(
                        &conn,
                        IngestSampleRequest {
                            source: Some("arena".to_owned()),
                            model_id: winner_model,
                            status_code: Some(200),
                            latency_ms: Some(comp.metrics.latency_ms),
                            score: Some(comp.metrics.score),
                            verdict: Some(SampleVerdict::Edited),
                            tags: vec!["arena-auto".to_owned(), "dpo-pair".to_owned()],
                            prompt: case.prompt.clone(),
                            original_output: rejected,
                            ideal_output: Some(chosen),
                            metadata: Some(serde_json::json!({
                                "arenaRunId": run.run_id,
                                "caseId": case.case_id,
                            })),
                        },
                    )?;
                    sample_ids.push(sample.id);
                    newly_created += 1;
                }
            }
        }

        if sample_ids.is_empty() {
            return Err(StudioError::bad_request(
                "no_dpo_pairs",
                "no non-tie voted preference pairs available to export (cast votes or pass \
                 `includeScoredPairs: true`)",
            ));
        }

        let snap = create_snapshot_conn(
            &conn,
            CreateSnapshotRequest {
                name: snapshot_name,
                format: SnapshotFormat::Dpo,
                sample_ids,
                filter: None,
                max_items: None,
            },
        )?;
        Ok::<_, StudioError>((snap, newly_created))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "snapshot": snapshot,
            "createdSamples": created_samples,
        })),
    ))
}
