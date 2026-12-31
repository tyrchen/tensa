//! Real-Time GPU & Training Hardware Bottleneck Telemetry (`crates/studio/src/telemetry.rs`).
//!
//! Stores, streams (SSE), and deterministically diagnoses per-step hardware efficiency metrics
//! (HBM bandwidth/utilization, Tensor Core MFU, non-pad packing efficiency, VRAM headroom,
//! CUDA Graph replays, throughput, loss/grad norm) with full backward compatibility for legacy
//! runs that omit hardware counters.
#![forbid(unsafe_code)]

use std::{convert::Infallible, time::Duration};

use axum::{
    Json,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{
        IntoResponse,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream::{self, Stream, StreamExt};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::error::RecvError;

use crate::{
    error::{MAX_ID_BYTES, StudioError, now_unix_ms, validate_finite_range, validate_identifier},
    store::StudioStore,
};

const MAX_BATCH_POINTS: usize = 500;
const MAX_HISTORY_POINTS: usize = 2_000;

/// Single-source-of-truth hardware bottleneck classification computed in Rust.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BottleneckKind {
    /// Healthy Tensor Core compute-bound execution.
    ComputeBoundHealthy,
    /// Memory bandwidth saturated while Tensor Core MFU remains low.
    HbmBound,
    /// Excessive padding waste (`effective_non_pad_token_pct < 70%`).
    PaddingWasted,
    /// CPU kernel-launch overhead limiting both Tensor Cores and HBM (CUDA Graph inactive).
    LaunchBound,
    /// Critical VRAM utilization (`> 92%` of total VRAM) risking OOM.
    VramPressure,
    /// Legacy or partial telemetry missing hardware efficiency counters.
    TelemetryIncomplete,
}

/// Severity tier accompanying a [`HardwareDiagnosis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosisSeverity {
    /// Healthy utilization profile.
    Healthy,
    /// Actionable performance bottleneck.
    Warning,
    /// Critical headroom / stability risk.
    Critical,
    /// Informational fallback for legacy runs.
    Info,
}

/// Deterministic hardware bottleneck diagnosis derived strictly from Rust thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareDiagnosis {
    /// Machine-readable bottleneck category.
    pub kind: BottleneckKind,
    /// Display badge string for Studio UI.
    pub badge: String,
    /// Severity tier (`healthy`, `warning`, `critical`, `info`).
    pub severity: DiagnosisSeverity,
    /// Concise human-readable diagnosis summary.
    pub summary: String,
    /// Concrete remediation guidance.
    pub recommendation: String,
    /// Key measured metrics that triggered this classification.
    pub triggered_metrics: serde_json::Value,
}

/// One per-step training & hardware telemetry sample.
///
/// All hardware efficiency fields are optional so legacy runs emitting only `loss` / `gradNorm`
/// ingest and render cleanly with [`BottleneckKind::TelemetryIncomplete`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TelemetryPoint {
    /// Monotonic training step index.
    pub step: u64,
    /// Sample timestamp in Unix milliseconds (defaults to server receipt time if omitted).
    #[serde(default)]
    pub timestamp_unix_ms: Option<u64>,
    /// Training loss / mean NLL.
    #[serde(default)]
    pub loss: Option<f64>,
    /// Gradient L2 norm.
    #[serde(default)]
    pub grad_norm: Option<f64>,
    /// Optimizer learning rate.
    #[serde(default)]
    pub learning_rate: Option<f64>,
    /// Achieved HBM bandwidth in GB/s.
    #[serde(default)]
    pub hbm_bandwidth_gbps: Option<f64>,
    /// Achieved HBM bandwidth utilization (`0.0..=100.0`).
    #[serde(default)]
    pub hbm_utilization_pct: Option<f64>,
    /// Model FLOPs Utilization on Tensor Cores (`0.0..=100.0`).
    #[serde(default)]
    pub tensor_core_mfu_pct: Option<f64>,
    /// Percentage of non-padding effective tokens per micro-batch (`0.0..=100.0`).
    #[serde(default)]
    pub effective_non_pad_token_pct: Option<f64>,
    /// Throughput in tokens/sec.
    #[serde(default)]
    pub tokens_per_sec: Option<f64>,
    /// Wall-clock step duration in milliseconds.
    #[serde(default)]
    pub step_time_ms: Option<f64>,
    /// Active VRAM consumption in MiB.
    #[serde(default)]
    pub vram_used_mib: Option<f64>,
    /// Total device VRAM capacity in MiB.
    #[serde(default)]
    pub vram_total_mib: Option<f64>,
    /// Cumulative or per-window CUDA Graph replay count.
    #[serde(default)]
    pub cuda_graph_replays: Option<u64>,
}

/// Request payload for `POST /v1/studio/telemetry/runs/{run_id}/points`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct IngestTelemetryRequest {
    /// Single telemetry point (optional if `points` is provided).
    #[serde(default)]
    pub point: Option<TelemetryPoint>,
    /// Batch of up to 500 telemetry points.
    #[serde(default)]
    pub points: Vec<TelemetryPoint>,
}

/// Query parameters for `GET /v1/studio/telemetry/runs/{run_id}`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GetTelemetryQuery {
    /// Maximum number of recent step points to return (`1..=2000`, default `500`).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Aggregate telemetry statistics for a run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryRunSummary {
    /// Training run or job identifier.
    pub run_id: String,
    /// Number of stored points.
    pub point_count: usize,
    /// Latest step observed.
    pub latest_step: u64,
    /// Latest timestamp in Unix milliseconds.
    pub latest_timestamp_unix_ms: u64,
    /// Latest point snapshot.
    pub latest: TelemetryPoint,
    /// Deterministic hardware bottleneck diagnosis computed in Rust.
    pub diagnosis: HardwareDiagnosis,
}

/// Full telemetry history response for `GET /v1/studio/telemetry/runs/{run_id}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryHistoryResponse {
    /// Training run identifier.
    pub run_id: String,
    /// Ordered telemetry points (oldest to newest).
    pub points: Vec<TelemetryPoint>,
    /// Aggregate diagnosis from the latest point (or incomplete fallback when empty).
    pub diagnosis: HardwareDiagnosis,
}

/// Live SSE broadcast payload pushed whenever a new telemetry point is ingested.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryStreamFrame {
    /// Training run identifier.
    pub run_id: String,
    /// Newly ingested telemetry point.
    pub point: TelemetryPoint,
    /// Recomputed deterministic hardware diagnosis.
    pub diagnosis: HardwareDiagnosis,
}

/// Deterministically classifies the primary GPU/training bottleneck from a telemetry point.
///
/// This function is the single source of truth shared across HTTP history responses, SSE frames,
/// and UI badges — frontend components render the returned diagnosis verbatim.
#[must_use]
pub fn classify_hardware_bottleneck(point: &TelemetryPoint) -> HardwareDiagnosis {
    // 1. Critical VRAM pressure (> 92% of total VRAM) takes highest priority to prevent OOM.
    if let (Some(used), Some(total)) = (point.vram_used_mib, point.vram_total_mib)
        && total > 0.0
    {
        let ratio = used / total;
        if ratio > 0.92 {
            let pct = ratio * 100.0;
            return HardwareDiagnosis {
                kind: BottleneckKind::VramPressure,
                badge: "VRAM-Pressure (>92%)".to_owned(),
                severity: DiagnosisSeverity::Critical,
                summary: format!(
                    "VRAM utilization is {pct:.1}% ({used:.0} / {total:.0} MiB), risking imminent \
                     OOM."
                ),
                recommendation: "Enable 8-bit AdamW, activation checkpointing, or lower \
                                 micro-batch size / sequence length."
                    .to_owned(),
                triggered_metrics: serde_json::json!({
                    "vramUsedMib": used,
                    "vramTotalMib": total,
                    "vramUtilizationPct": (pct * 10.0).round() / 10.0,
                }),
            };
        }
    }

    // 2. Padding waste (< 70% effective non-pad tokens).
    if let Some(eff_pct) = point.effective_non_pad_token_pct
        && eff_pct < 70.0
    {
        return HardwareDiagnosis {
            kind: BottleneckKind::PaddingWasted,
            badge: "Padding-Wasted (<70% eff tokens)".to_owned(),
            severity: DiagnosisSeverity::Warning,
            summary: format!(
                "Only {eff_pct:.1}% of batch tokens are non-pad; over {:.1}% of compute is wasted \
                 on padding.",
                100.0 - eff_pct
            ),
            recommendation: "Enable Varlen BFD sequence packing (`varlenPacking: true`) to push \
                             effective token utilization above 90%."
                .to_owned(),
            triggered_metrics: serde_json::json!({
                "effectiveNonPadTokenPct": eff_pct,
            }),
        };
    }

    // 3. Kernel launch-bound: CUDA Graph replays == 0 with both Tensor Core MFU and HBM util low.
    if point.cuda_graph_replays == Some(0)
        && point.tensor_core_mfu_pct.is_some_and(|mfu| mfu < 35.0)
        && point.hbm_utilization_pct.is_none_or(|hbm| hbm < 60.0)
    {
        let mfu = point.tensor_core_mfu_pct.unwrap_or(0.0);
        let hbm = point.hbm_utilization_pct;
        return HardwareDiagnosis {
            kind: BottleneckKind::LaunchBound,
            badge: "Launch-Bound (Enable CUDA Graph)".to_owned(),
            severity: DiagnosisSeverity::Warning,
            summary: format!(
                "Tensor Core MFU ({mfu:.1}%) and HBM utilization are both under-saturated with 0 \
                 CUDA Graph replays."
            ),
            recommendation: "Enable CUDA Graph capture/replay and kernel fusion to eliminate CPU \
                             launch overhead."
                .to_owned(),
            triggered_metrics: serde_json::json!({
                "cudaGraphReplays": 0,
                "tensorCoreMfuPct": mfu,
                "hbmUtilizationPct": hbm,
            }),
        };
    }

    // 4. HBM memory-bandwidth bound: high HBM utilization with low Tensor Core MFU.
    if let Some(hbm_pct) = point.hbm_utilization_pct
        && hbm_pct >= 75.0
        && point.tensor_core_mfu_pct.is_none_or(|mfu| mfu < 45.0)
    {
        return HardwareDiagnosis {
            kind: BottleneckKind::HbmBound,
            badge: "HBM-Bound".to_owned(),
            severity: DiagnosisSeverity::Warning,
            summary: format!(
                "HBM utilization is high ({hbm_pct:.1}%) while Tensor Core MFU remains low \
                 ({:.1}%).",
                point.tensor_core_mfu_pct.unwrap_or(0.0)
            ),
            recommendation: "Increase arithmetic intensity via fused RMSNorm/SwiGLU/CCE kernels, \
                             larger micro-batches, or FP8/BF16 Tensor Core paths."
                .to_owned(),
            triggered_metrics: serde_json::json!({
                "hbmUtilizationPct": hbm_pct,
                "hbmBandwidthGbps": point.hbm_bandwidth_gbps,
                "tensorCoreMfuPct": point.tensor_core_mfu_pct,
            }),
        };
    }

    // 5. Healthy compute-bound regime when hardware metrics are present.
    if point.tensor_core_mfu_pct.is_some()
        || point.hbm_utilization_pct.is_some()
        || point.hbm_bandwidth_gbps.is_some()
    {
        return HardwareDiagnosis {
            kind: BottleneckKind::ComputeBoundHealthy,
            badge: "Compute-Bound (Healthy)".to_owned(),
            severity: DiagnosisSeverity::Healthy,
            summary: format!(
                "Tensor Cores are well-utilized (MFU {:.1}%, HBM {:.1}%) with healthy packing and \
                 VRAM headroom.",
                point.tensor_core_mfu_pct.unwrap_or(0.0),
                point.hbm_utilization_pct.unwrap_or(0.0),
            ),
            recommendation: "Hardware efficiency is balanced; scale dataset quality or run \
                             hyperparameter sweeps."
                .to_owned(),
            triggered_metrics: serde_json::json!({
                "tensorCoreMfuPct": point.tensor_core_mfu_pct,
                "hbmUtilizationPct": point.hbm_utilization_pct,
                "hbmBandwidthGbps": point.hbm_bandwidth_gbps,
                "effectiveNonPadTokenPct": point.effective_non_pad_token_pct,
                "cudaGraphReplays": point.cuda_graph_replays,
            }),
        };
    }

    // 6. Fallback for legacy or partial runs lacking hardware telemetry counters.
    HardwareDiagnosis {
        kind: BottleneckKind::TelemetryIncomplete,
        badge: "Legacy / Partial Telemetry".to_owned(),
        severity: DiagnosisSeverity::Info,
        summary: "Hardware efficiency counters (MFU, HBM, packing, VRAM) were not emitted for \
                  this run."
            .to_owned(),
        recommendation: "Upgrade the training emitter to include Phase 4 hardware counters for \
                         automated bottleneck diagnosis."
            .to_owned(),
        triggered_metrics: serde_json::json!({
            "step": point.step,
            "loss": point.loss,
            "tokensPerSec": point.tokens_per_sec,
        }),
    }
}

fn validate_point(mut p: TelemetryPoint) -> Result<TelemetryPoint, StudioError> {
    if let Some(v) = p.loss {
        validate_finite_range(v, "loss", -1e6, 1e6)?;
    }
    if let Some(v) = p.grad_norm {
        validate_finite_range(v, "gradNorm", 0.0, 1e9)?;
    }
    if let Some(v) = p.learning_rate {
        validate_finite_range(v, "learningRate", 0.0, 100.0)?;
    }
    if let Some(v) = p.hbm_bandwidth_gbps {
        validate_finite_range(v, "hbmBandwidthGbps", 0.0, 50_000.0)?;
    }
    if let Some(v) = p.hbm_utilization_pct {
        validate_finite_range(v, "hbmUtilizationPct", 0.0, 100.0)?;
    }
    if let Some(v) = p.tensor_core_mfu_pct {
        validate_finite_range(v, "tensorCoreMfuPct", 0.0, 100.0)?;
    }
    if let Some(v) = p.effective_non_pad_token_pct {
        validate_finite_range(v, "effectiveNonPadTokenPct", 0.0, 100.0)?;
    }
    if let Some(v) = p.tokens_per_sec {
        validate_finite_range(v, "tokensPerSec", 0.0, 100_000_000.0)?;
    }
    if let Some(v) = p.step_time_ms {
        validate_finite_range(v, "stepTimeMs", 0.0, 3_600_000.0)?;
    }
    if let Some(v) = p.vram_used_mib {
        validate_finite_range(v, "vramUsedMib", 0.0, 10_000_000.0)?;
    }
    if let Some(v) = p.vram_total_mib {
        validate_finite_range(v, "vramTotalMib", 0.0, 10_000_000.0)?;
    }
    if p.timestamp_unix_ms.is_none() {
        p.timestamp_unix_ms = Some(now_unix_ms());
    }
    Ok(p)
}

fn parse_point_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TelemetryPoint> {
    let step_i: i64 = row.get(0)?;
    let ts_i: i64 = row.get(1)?;
    let replays_i: Option<i64> = row.get(13)?;
    Ok(TelemetryPoint {
        step: u64::try_from(step_i).unwrap_or(0),
        timestamp_unix_ms: Some(u64::try_from(ts_i).unwrap_or(0)),
        loss: row.get(2)?,
        grad_norm: row.get(3)?,
        learning_rate: row.get(4)?,
        hbm_bandwidth_gbps: row.get(5)?,
        hbm_utilization_pct: row.get(6)?,
        tensor_core_mfu_pct: row.get(7)?,
        effective_non_pad_token_pct: row.get(8)?,
        tokens_per_sec: row.get(9)?,
        step_time_ms: row.get(10)?,
        vram_used_mib: row.get(11)?,
        vram_total_mib: row.get(12)?,
        cuda_graph_replays: replays_i.and_then(|v| u64::try_from(v).ok()),
    })
}

fn load_run_points(
    conn: &Connection,
    run_id: &str,
    limit: usize,
) -> Result<Vec<TelemetryPoint>, StudioError> {
    let limit_i64 = i64::try_from(limit.clamp(1, MAX_HISTORY_POINTS)).unwrap_or(500);
    let mut stmt = conn
        .prepare(
            "SELECT step, timestamp_unix_ms, loss, grad_norm, learning_rate,
                    hbm_bandwidth_gbps, hbm_utilization_pct, tensor_core_mfu_pct,
                    effective_non_pad_token_pct, tokens_per_sec, step_time_ms,
                    vram_used_mib, vram_total_mib, cuda_graph_replays
             FROM (
                 SELECT id, step, timestamp_unix_ms, loss, grad_norm, learning_rate,
                        hbm_bandwidth_gbps, hbm_utilization_pct, tensor_core_mfu_pct,
                        effective_non_pad_token_pct, tokens_per_sec, step_time_ms,
                        vram_used_mib, vram_total_mib, cuda_graph_replays
                 FROM telemetry_points
                 WHERE run_id = ?1
                 ORDER BY step DESC, id DESC
                 LIMIT ?2
             )
             ORDER BY step ASC, id ASC",
        )
        .map_err(|e| StudioError::internal("db_query_error", format!("prepare telemetry: {e}")))?;
    let rows = stmt
        .query_map(params![run_id, limit_i64], parse_point_row)
        .map_err(|e| StudioError::internal("db_query_error", format!("query telemetry: {e}")))?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| {
            StudioError::internal("db_decode_error", format!("decode telemetry: {e}"))
        })?);
    }
    Ok(out)
}

/// `POST /v1/studio/telemetry/runs/{run_id}/points`
pub async fn post_telemetry_points(
    State(store): State<StudioStore>,
    Path(run_id): Path<String>,
    Json(req): Json<IngestTelemetryRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let safe_run_id = validate_identifier(&run_id, "runId", MAX_ID_BYTES)?;
    let mut incoming = Vec::new();
    if let Some(p) = req.point {
        incoming.push(p);
    }
    incoming.extend(req.points);
    if incoming.is_empty() || incoming.len() > MAX_BATCH_POINTS {
        return Err(StudioError::bad_request(
            "invalid_batch",
            format!("must supply 1..={MAX_BATCH_POINTS} telemetry points"),
        ));
    }
    let mut validated = Vec::with_capacity(incoming.len());
    for pt in incoming {
        validated.push(validate_point(pt)?);
    }

    let store_bg = store.clone();
    let run_id_bg = safe_run_id.clone();
    let persisted = tokio::task::spawn_blocking(move || {
        let mut conn = store_bg.open_conn()?;
        let tx = conn.transaction().map_err(|e| {
            StudioError::internal("db_tx_error", format!("begin telemetry tx: {e}"))
        })?;
        for p in &validated {
            tx.execute(
                "INSERT INTO telemetry_points
                 (run_id, step, timestamp_unix_ms, loss, grad_norm, learning_rate,
                  hbm_bandwidth_gbps, hbm_utilization_pct, tensor_core_mfu_pct,
                  effective_non_pad_token_pct, tokens_per_sec, step_time_ms,
                  vram_used_mib, vram_total_mib, cuda_graph_replays)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
                params![
                    &run_id_bg,
                    i64::try_from(p.step).unwrap_or(0),
                    i64::try_from(p.timestamp_unix_ms.unwrap_or(0)).unwrap_or(0),
                    p.loss,
                    p.grad_norm,
                    p.learning_rate,
                    p.hbm_bandwidth_gbps,
                    p.hbm_utilization_pct,
                    p.tensor_core_mfu_pct,
                    p.effective_non_pad_token_pct,
                    p.tokens_per_sec,
                    p.step_time_ms,
                    p.vram_used_mib,
                    p.vram_total_mib,
                    p.cuda_graph_replays.and_then(|v| i64::try_from(v).ok()),
                ],
            )
            .map_err(|e| {
                StudioError::internal("db_insert_error", format!("insert telemetry point: {e}"))
            })?;
        }
        tx.commit()
            .map_err(|e| StudioError::internal("db_tx_error", format!("commit telemetry: {e}")))?;
        Ok::<_, StudioError>(validated)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    let mut latest_diag = None;
    for pt in &persisted {
        let diag = classify_hardware_bottleneck(pt);
        store.publish_telemetry(
            &safe_run_id,
            TelemetryStreamFrame {
                run_id: safe_run_id.clone(),
                point: pt.clone(),
                diagnosis: diag.clone(),
            },
        );
        latest_diag = Some(diag);
    }

    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "runId": safe_run_id,
            "ingested": persisted.len(),
            "diagnosis": latest_diag,
        })),
    ))
}

/// `GET /v1/studio/telemetry/runs`
pub async fn list_telemetry_runs(
    State(store): State<StudioStore>,
) -> Result<impl IntoResponse, StudioError> {
    let runs = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT run_id, COUNT(*), MAX(timestamp_unix_ms)
                 FROM telemetry_points
                 GROUP BY run_id
                 ORDER BY MAX(timestamp_unix_ms) DESC
                 LIMIT 100",
            )
            .map_err(|e| StudioError::internal("db_query_error", format!("list runs: {e}")))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .map_err(|e| StudioError::internal("db_query_error", format!("query runs: {e}")))?;
        let mut summaries = Vec::new();
        for r in rows {
            let (run_id, cnt_i, ts_i) = r.map_err(|e| {
                StudioError::internal("db_decode_error", format!("decode run: {e}"))
            })?;
            let pts = load_run_points(&conn, &run_id, 1)?;
            if let Some(latest) = pts.into_iter().last() {
                let diagnosis = classify_hardware_bottleneck(&latest);
                summaries.push(TelemetryRunSummary {
                    run_id,
                    point_count: usize::try_from(cnt_i).unwrap_or(0),
                    latest_step: latest.step,
                    latest_timestamp_unix_ms: u64::try_from(ts_i).unwrap_or(0),
                    latest,
                    diagnosis,
                });
            }
        }
        Ok::<_, StudioError>(summaries)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((StatusCode::OK, Json(serde_json::json!({ "runs": runs }))))
}

/// `GET /v1/studio/telemetry/runs/{run_id}`
pub async fn get_telemetry_run(
    State(store): State<StudioStore>,
    Path(run_id): Path<String>,
    Query(q): Query<GetTelemetryQuery>,
) -> Result<impl IntoResponse, StudioError> {
    let safe_run_id = validate_identifier(&run_id, "runId", MAX_ID_BYTES)?;
    let limit = q.limit.unwrap_or(500).clamp(1, MAX_HISTORY_POINTS);
    let resp = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let points = load_run_points(&conn, &safe_run_id, limit)?;
        let diagnosis = points.last().map_or_else(
            || {
                classify_hardware_bottleneck(&TelemetryPoint {
                    step: 0,
                    timestamp_unix_ms: None,
                    loss: None,
                    grad_norm: None,
                    learning_rate: None,
                    hbm_bandwidth_gbps: None,
                    hbm_utilization_pct: None,
                    tensor_core_mfu_pct: None,
                    effective_non_pad_token_pct: None,
                    tokens_per_sec: None,
                    step_time_ms: None,
                    vram_used_mib: None,
                    vram_total_mib: None,
                    cuda_graph_replays: None,
                })
            },
            classify_hardware_bottleneck,
        );
        Ok::<_, StudioError>(TelemetryHistoryResponse {
            run_id: safe_run_id,
            points,
            diagnosis,
        })
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;
    Ok((StatusCode::OK, Json(resp)))
}

/// `GET /v1/studio/telemetry/runs/{run_id}/stream` (SSE live hardware telemetry stream)
pub async fn stream_telemetry_run(
    State(store): State<StudioStore>,
    Path(run_id): Path<String>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, StudioError> {
    let safe_run_id = validate_identifier(&run_id, "runId", MAX_ID_BYTES)?;
    let rx = store.subscribe_telemetry(&safe_run_id);

    let store_bg = store.clone();
    let run_id_bg = safe_run_id.clone();
    let initial = tokio::task::spawn_blocking(move || {
        let conn = store_bg.open_conn()?;
        let points = load_run_points(&conn, &run_id_bg, 200)?;
        let diagnosis = points.last().map(classify_hardware_bottleneck);
        Ok::<_, StudioError>(serde_json::json!({
            "runId": run_id_bg,
            "points": points,
            "diagnosis": diagnosis,
        }))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    let init_event = Event::default().event("snapshot").data(initial.to_string());
    let init_stream = stream::once(async move { Ok::<Event, Infallible>(init_event) });

    let live_stream = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(frame) => {
                    let data = serde_json::to_string(&frame).unwrap_or_else(|_| "{}".to_owned());
                    let ev = Event::default().event("telemetry").data(data);
                    return Some((Ok::<Event, Infallible>(ev), rx));
                }
                Err(RecvError::Lagged(_)) => continue,
                Err(RecvError::Closed) => return None,
            }
        }
    });

    Ok(Sse::new(init_stream.chain(live_stream)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("ping"),
    ))
}
