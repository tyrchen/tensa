//! Pull-based single-GPU training worker lease, heartbeat, and spot-parking control plane
//! (`/v1/train/worker/*`, `clade:DES-553` §4, `clade:PLAN-126` Phase 4).
//!
//! Workers pull tasks over HTTP without holding database or storage credentials. Leases expire
//! automatically if a spot/Colab GPU disappears, and workers can call `/park` on preemption to
//! persist their checkpoint path and return the task cleanly to the queue.
#![forbid(unsafe_code)]

use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{Json, extract::State, http::StatusCode, response::IntoResponse};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tensa_server::{TensaServerState, routes::api_error};
use uuid::Uuid;

const DEFAULT_LEASE_TTL_SECS: u64 = 120;
const MAX_WORKER_ID_BYTES: usize = 64;
const MAX_FIELD_BYTES: usize = 512;
const MAX_ERROR_BYTES: usize = 2048;
const MAX_WORKERS: usize = 128;
const MAX_TASKS_IN_QUEUE: usize = 512;

fn validate_bounded_str(
    s: &str,
    label: &str,
    max_bytes: usize,
    allow_empty: bool,
) -> Result<(), (StatusCode, &'static str, String)> {
    if (!allow_empty && s.is_empty())
        || s.len() > max_bytes
        || s.contains('\0')
        || s.bytes().any(|b| b.is_ascii_control() && b != b'\n')
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("{label} must be bounded to <= {max_bytes} bytes without control chars"),
        ));
    }
    Ok(())
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn validate_id(s: &str, label: &str) -> Result<(), (StatusCode, &'static str, String)> {
    if s.is_empty()
        || s.len() > MAX_WORKER_ID_BYTES
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("{label} must be 1..={MAX_WORKER_ID_BYTES} ASCII [a-zA-Z0-9._-]"),
        ));
    }
    Ok(())
}

/// Lifecycle state of a pull-based worker task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerTaskStatus {
    /// Waiting to be leased by a matching single-GPU worker.
    Pending,
    /// Actively leased by a worker.
    Leased,
    /// Gracefully parked after preemption with a resumable checkpoint.
    Parked,
    /// Completed successfully.
    Completed,
    /// Failed terminally.
    Failed,
}

/// Registered single-GPU worker metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerInfo {
    /// Worker identifier.
    pub worker_id: String,
    /// Available single-GPU VRAM in GiB.
    pub vram_gib: u64,
    /// Host OS / accelerator label.
    pub device: String,
    /// Last seen UTC timestamp (seconds).
    pub last_seen_unix_secs: u64,
}

/// One queued or active training task in [`TrainWorkerQueue`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerTaskRecord {
    /// Unique task identifier.
    pub task_id: String,
    /// Training method (`sft_lora`, `full_ft`, `full_qat`, `distill`, `dpo`, `grpo`).
    pub method: String,
    /// Base model path or HF repo ID.
    pub model: String,
    /// Training dataset path or URI.
    pub data: String,
    /// Destination artifact directory.
    pub out: String,
    /// Minimum required single-GPU VRAM in GiB.
    pub min_vram_gib: u64,
    /// Serialized `TrainRecipeV2` JSON payload.
    pub recipe: serde_json::Value,
    /// Current lifecycle state.
    pub status: WorkerTaskStatus,
    /// Worker currently holding the lease, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leased_by: Option<String>,
    /// Lease expiration UTC timestamp (seconds).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_expires_unix_secs: Option<u64>,
    /// Latest atomic checkpoint path saved during parking or heartbeat.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<String>,
    /// Latest reported optimizer step.
    pub step: u64,
    /// Latest reported scalar loss.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_loss: Option<f32>,
    /// Terminal error message if `Failed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Creation timestamp (seconds).
    pub created_unix_secs: u64,
}

/// Concurrent in-memory pull-based worker queue stored as a [`TensaServerState`] extension.
#[derive(Debug, Default)]
pub struct TrainWorkerQueue {
    workers: DashMap<String, WorkerInfo>,
    tasks: DashMap<String, WorkerTaskRecord>,
}

impl TrainWorkerQueue {
    /// Retrieves the shared [`TrainWorkerQueue`] from server state.
    #[must_use]
    pub fn from_state(state: &TensaServerState) -> Arc<Self> {
        crate::train_manager(state).worker_queue()
    }

    fn evict_oldest_terminal_if_full(&self) -> bool {
        if self.tasks.len() < MAX_TASKS_IN_QUEUE {
            return true;
        }
        let oldest = self
            .tasks
            .iter()
            .filter(|e| {
                matches!(
                    e.value().status,
                    WorkerTaskStatus::Completed | WorkerTaskStatus::Failed
                )
            })
            .min_by_key(|e| (e.value().created_unix_secs, e.key().clone()))
            .map(|e| e.key().clone());
        if let Some(id) = oldest {
            self.tasks.remove(&id);
            return self.tasks.len() < MAX_TASKS_IN_QUEUE;
        }
        false
    }

    fn reclaim_expired_leases(&self, now: u64) {
        for mut entry in self.tasks.iter_mut() {
            let t = entry.value_mut();
            if t.status == WorkerTaskStatus::Leased
                && t.lease_expires_unix_secs.is_some_and(|exp| exp <= now)
            {
                t.status = WorkerTaskStatus::Pending;
                t.leased_by = None;
                t.lease_expires_unix_secs = None;
            }
        }
    }
}

/// Request body for `POST /v1/train/worker/register`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerRegisterRequest {
    /// Worker identifier.
    pub worker_id: String,
    /// Single-GPU VRAM in GiB.
    pub vram_gib: u64,
    /// Device / OS description.
    #[serde(default)]
    pub device: String,
}

/// Request body for `POST /v1/train/worker/enqueue`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerEnqueueRequest {
    /// Training method tag.
    pub method: String,
    /// Model spec.
    pub model: String,
    /// Dataset spec.
    pub data: String,
    /// Output directory.
    pub out: String,
    /// Minimum VRAM required in GiB.
    #[serde(default = "default_min_vram")]
    pub min_vram_gib: u64,
    /// Recipe JSON payload.
    #[serde(default)]
    pub recipe: serde_json::Value,
}

const fn default_min_vram() -> u64 {
    8
}

/// Request body for `POST /v1/train/worker/lease`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerLeaseRequest {
    /// Requesting worker identifier.
    pub worker_id: String,
    /// Available single-GPU VRAM on this worker in GiB.
    pub vram_gib: u64,
    /// Optional custom lease TTL in seconds (`10..=600`).
    #[serde(default)]
    pub lease_ttl_secs: Option<u64>,
}

/// Request body for `POST /v1/train/worker/heartbeat`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerHeartbeatRequest {
    /// Worker identifier.
    pub worker_id: String,
    /// Leased task identifier.
    pub task_id: String,
    /// Current step.
    #[serde(default)]
    pub step: u64,
    /// Optional scalar loss.
    #[serde(default)]
    pub loss: Option<f32>,
    /// Optional checkpoint directory path.
    #[serde(default)]
    pub checkpoint_dir: Option<String>,
}

/// Request body for `POST /v1/train/worker/park`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerParkRequest {
    /// Worker identifier.
    pub worker_id: String,
    /// Task identifier being parked due to preemption / spot eviction.
    pub task_id: String,
    /// Path to atomic checkpoint written before parking.
    #[serde(default)]
    pub checkpoint_dir: Option<String>,
    /// Completed step count at park time.
    #[serde(default)]
    pub step: u64,
}

/// Request body for `POST /v1/train/worker/complete`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerCompleteRequest {
    /// Worker identifier.
    pub worker_id: String,
    /// Task identifier.
    pub task_id: String,
    /// Whether the training task succeeded.
    pub succeeded: bool,
    /// Optional error message when `succeeded == false`.
    #[serde(default)]
    pub error: Option<String>,
}

/// `POST /v1/train/worker/register`
pub async fn post_worker_register(
    State(state): State<TensaServerState>,
    Json(req): Json<WorkerRegisterRequest>,
) -> impl IntoResponse {
    if let Err((st, code, msg)) = validate_id(&req.worker_id, "workerId") {
        return api_error(st, code, msg);
    }
    if let Err((st, code, msg)) = validate_bounded_str(&req.device, "device", 128, true) {
        return api_error(st, code, msg);
    }
    let q = TrainWorkerQueue::from_state(&state);
    if !q.workers.contains_key(&req.worker_id) && q.workers.len() >= MAX_WORKERS {
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "worker_registry_full",
            format!("worker registry reached capacity ({MAX_WORKERS})"),
        );
    }
    let info = WorkerInfo {
        worker_id: req.worker_id.clone(),
        vram_gib: req.vram_gib,
        device: if req.device.is_empty() {
            "unknown".to_owned()
        } else {
            req.device
        },
        last_seen_unix_secs: now_unix_s(),
    };
    q.workers.insert(req.worker_id, info.clone());
    (StatusCode::OK, Json(info)).into_response()
}

/// `POST /v1/train/worker/enqueue`
pub async fn post_worker_enqueue(
    State(state): State<TensaServerState>,
    Json(req): Json<WorkerEnqueueRequest>,
) -> impl IntoResponse {
    if let Err((st, code, msg)) = validate_id(&req.method, "method") {
        return api_error(st, code, msg);
    }
    for (val, label) in [
        (&req.model, "model"),
        (&req.data, "data"),
        (&req.out, "out"),
    ] {
        if let Err((st, code, msg)) = validate_bounded_str(val, label, MAX_FIELD_BYTES, false) {
            return api_error(st, code, msg);
        }
    }
    let q = TrainWorkerQueue::from_state(&state);
    if !q.evict_oldest_terminal_if_full() {
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "queue_full",
            format!("worker queue reached active capacity ({MAX_TASKS_IN_QUEUE})"),
        );
    }
    let task_id = format!("wt-{}", Uuid::new_v4().simple());
    let rec = WorkerTaskRecord {
        task_id: task_id.clone(),
        method: req.method,
        model: req.model,
        data: req.data,
        out: req.out,
        min_vram_gib: req.min_vram_gib.max(1),
        recipe: req.recipe,
        status: WorkerTaskStatus::Pending,
        leased_by: None,
        lease_expires_unix_secs: None,
        checkpoint_dir: None,
        step: 0,
        last_loss: None,
        error: None,
        created_unix_secs: now_unix_s(),
    };
    q.tasks.insert(task_id, rec.clone());
    (StatusCode::CREATED, Json(rec)).into_response()
}

/// `POST /v1/train/worker/lease`
pub async fn post_worker_lease(
    State(state): State<TensaServerState>,
    Json(req): Json<WorkerLeaseRequest>,
) -> impl IntoResponse {
    if let Err((st, code, msg)) = validate_id(&req.worker_id, "workerId") {
        return api_error(st, code, msg);
    }
    let now = now_unix_s();
    let ttl = req
        .lease_ttl_secs
        .unwrap_or(DEFAULT_LEASE_TTL_SECS)
        .clamp(10, 600);
    let q = TrainWorkerQueue::from_state(&state);
    q.reclaim_expired_leases(now);
    if let Some(mut w) = q.workers.get_mut(&req.worker_id) {
        w.last_seen_unix_secs = now;
        w.vram_gib = req.vram_gib;
    }

    // Pick oldest pending or parked task that fits this worker's VRAM.
    let mut candidate_id: Option<(u64, String)> = None;
    for entry in q.tasks.iter() {
        let t = entry.value();
        if matches!(
            t.status,
            WorkerTaskStatus::Pending | WorkerTaskStatus::Parked
        ) && t.min_vram_gib <= req.vram_gib
        {
            let key = (t.created_unix_secs, t.task_id.clone());
            if candidate_id.as_ref().is_none_or(|cur| key < *cur) {
                candidate_id = Some(key);
            }
        }
    }

    let leased = candidate_id.and_then(|(_, id)| {
        q.tasks.get_mut(&id).and_then(|mut entry| {
            let t = entry.value_mut();
            if !matches!(
                t.status,
                WorkerTaskStatus::Pending | WorkerTaskStatus::Parked
            ) {
                return None;
            }
            t.status = WorkerTaskStatus::Leased;
            t.leased_by = Some(req.worker_id.clone());
            t.lease_expires_unix_secs = Some(now.saturating_add(ttl));
            Some(t.clone())
        })
    });

    (StatusCode::OK, Json(serde_json::json!({ "task": leased }))).into_response()
}

/// `POST /v1/train/worker/heartbeat`
pub async fn post_worker_heartbeat(
    State(state): State<TensaServerState>,
    Json(req): Json<WorkerHeartbeatRequest>,
) -> impl IntoResponse {
    if let Err((st, code, msg)) =
        validate_id(&req.worker_id, "workerId").and_then(|()| validate_id(&req.task_id, "taskId"))
    {
        return api_error(st, code, msg);
    }
    if let Some(ref cp) = req.checkpoint_dir
        && let Err((st, code, msg)) =
            validate_bounded_str(cp, "checkpointDir", MAX_FIELD_BYTES, false)
    {
        return api_error(st, code, msg);
    }
    let now = now_unix_s();
    let q = TrainWorkerQueue::from_state(&state);
    q.reclaim_expired_leases(now);
    let Some(mut entry) = q.tasks.get_mut(&req.task_id) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "worker task not found");
    };
    let t = entry.value_mut();
    if t.status != WorkerTaskStatus::Leased || t.leased_by.as_deref() != Some(&req.worker_id) {
        return api_error(
            StatusCode::CONFLICT,
            "lease_mismatch",
            "task is not leased by this worker",
        );
    }
    t.lease_expires_unix_secs = Some(now.saturating_add(DEFAULT_LEASE_TTL_SECS));
    t.step = req.step;
    if let Some(l) = req.loss {
        t.last_loss = Some(l);
    }
    if let Some(cp) = req.checkpoint_dir {
        t.checkpoint_dir = Some(cp);
    }
    (StatusCode::OK, Json(t.clone())).into_response()
}

/// `POST /v1/train/worker/park`
pub async fn post_worker_park(
    State(state): State<TensaServerState>,
    Json(req): Json<WorkerParkRequest>,
) -> impl IntoResponse {
    if let Err((st, code, msg)) =
        validate_id(&req.worker_id, "workerId").and_then(|()| validate_id(&req.task_id, "taskId"))
    {
        return api_error(st, code, msg);
    }
    if let Some(ref cp) = req.checkpoint_dir
        && let Err((st, code, msg)) =
            validate_bounded_str(cp, "checkpointDir", MAX_FIELD_BYTES, false)
    {
        return api_error(st, code, msg);
    }
    let q = TrainWorkerQueue::from_state(&state);
    q.reclaim_expired_leases(now_unix_s());
    let Some(mut entry) = q.tasks.get_mut(&req.task_id) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "worker task not found");
    };
    let t = entry.value_mut();
    if t.status != WorkerTaskStatus::Leased || t.leased_by.as_deref() != Some(&req.worker_id) {
        return api_error(
            StatusCode::CONFLICT,
            "lease_mismatch",
            "only the active leasing worker may park a task",
        );
    }
    t.status = WorkerTaskStatus::Parked;
    t.leased_by = None;
    t.lease_expires_unix_secs = None;
    t.step = req.step;
    if let Some(cp) = req.checkpoint_dir {
        t.checkpoint_dir = Some(cp);
    }
    (StatusCode::OK, Json(t.clone())).into_response()
}

/// `POST /v1/train/worker/complete`
pub async fn post_worker_complete(
    State(state): State<TensaServerState>,
    Json(req): Json<WorkerCompleteRequest>,
) -> impl IntoResponse {
    if let Err((st, code, msg)) =
        validate_id(&req.worker_id, "workerId").and_then(|()| validate_id(&req.task_id, "taskId"))
    {
        return api_error(st, code, msg);
    }
    if let Some(ref err_s) = req.error
        && let Err((st, code, msg)) = validate_bounded_str(err_s, "error", MAX_ERROR_BYTES, true)
    {
        return api_error(st, code, msg);
    }
    let q = TrainWorkerQueue::from_state(&state);
    q.reclaim_expired_leases(now_unix_s());
    let Some(mut entry) = q.tasks.get_mut(&req.task_id) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "worker task not found");
    };
    let t = entry.value_mut();
    if t.status != WorkerTaskStatus::Leased || t.leased_by.as_deref() != Some(&req.worker_id) {
        return api_error(
            StatusCode::CONFLICT,
            "lease_mismatch",
            "only the active leasing worker may complete a task",
        );
    }
    t.status = if req.succeeded {
        WorkerTaskStatus::Completed
    } else {
        WorkerTaskStatus::Failed
    };
    t.leased_by = None;
    t.lease_expires_unix_secs = None;
    t.error = req.error;
    (StatusCode::OK, Json(t.clone())).into_response()
}

/// `GET /v1/train/worker/status`
pub async fn get_worker_status(State(state): State<TensaServerState>) -> impl IntoResponse {
    let q = TrainWorkerQueue::from_state(&state);
    q.reclaim_expired_leases(now_unix_s());
    let workers: Vec<WorkerInfo> = q.workers.iter().map(|e| e.value().clone()).collect();
    let tasks: Vec<WorkerTaskRecord> = q.tasks.iter().map(|e| e.value().clone()).collect();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "workers": workers,
            "tasks": tasks,
        })),
    )
        .into_response()
}
