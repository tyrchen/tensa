//! HTTP and SSE lifecycle handlers for active training jobs (`/v1/train/jobs/*`).

use std::{convert::Infallible, sync::atomic::Ordering, time::Duration};

use axum::{
    Json,
    extract::{Path, State},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use tensa_lm_train::TrainJobEvent;
use tensa_server::{TensaServerState, wait_shutdown_rx};
use tokio::sync::broadcast;

use crate::train::types::{TrainApiError, TrainJobInfo, validate_identifier};

/// `GET /v1/train/jobs`
pub(in crate::train) async fn list_train_jobs(State(state): State<TensaServerState>) -> Response {
    let mut jobs: Vec<TrainJobInfo> = crate::train_manager(&state)
        .jobs
        .iter()
        .filter_map(|e| e.value().state.read().ok().map(|g| g.clone()))
        .collect();
    jobs.sort_by_key(|a| std::cmp::Reverse(a.created_at_unix_s));
    Json(serde_json::json!({ "jobs": jobs })).into_response()
}

/// `GET /v1/train/jobs/{id}`
pub(in crate::train) async fn get_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let info = entry.value().state.read().map(|g| g.clone());
    match info {
        Ok(i) => Json(i).into_response(),
        Err(_) => TrainApiError::internal("job state lock poisoned".to_owned()).into_response(),
    }
}

/// `DELETE /v1/train/jobs/{id}` — cancels a running job or removes a finished job record.
pub(in crate::train) async fn delete_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let is_active = entry
        .value()
        .state
        .read()
        .is_ok_and(|g| matches!(g.status.as_str(), "running" | "paused"));
    if is_active {
        entry.value().cancel.store(true, Ordering::Release);
        entry.value().pause_ctrl.cancel_and_wake();
        return Json(serde_json::json!({ "jobId": id, "status": "cancelling" })).into_response();
    }
    drop(entry);
    crate::train_manager(&state).jobs.remove(&id);
    Json(serde_json::json!({ "jobId": id, "deleted": true })).into_response()
}

/// `POST /v1/train/jobs/{id}/pause` — pauses a running job at the next step boundary so single-GPU
/// inference (`tensa serve`) gets full GPU priority without cancelling training (`clade:DES-559`).
pub(in crate::train) async fn pause_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let Ok(mut guard) = entry.value().state.write() else {
        return TrainApiError::internal("job state lock poisoned".to_owned()).into_response();
    };
    if guard.status != "running" {
        return TrainApiError::conflict(
            "invalid_job_state",
            format!("cannot pause job `{id}` in status `{}`", guard.status),
        )
        .into_response();
    }
    guard.status = "paused".to_owned();
    guard.phase = "paused".to_owned();
    guard.phase_detail = Some("Paused — GPU yielded to inference".to_owned());
    // Enforce lock ordering `job.state -> pause_ctrl.state` to prevent pause/resume races.
    entry.value().pause_ctrl.pause();
    let _ = entry.value().events.send(TrainJobEvent::Paused);
    drop(guard);
    Json(serde_json::json!({ "jobId": id, "status": "paused" })).into_response()
}

/// `POST /v1/train/jobs/{id}/resume` — resumes a paused training job immediately (`clade:DES-559`).
pub(in crate::train) async fn resume_train_job(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let Ok(mut guard) = entry.value().state.write() else {
        return TrainApiError::internal("job state lock poisoned".to_owned()).into_response();
    };
    if guard.status != "paused" {
        return TrainApiError::conflict(
            "invalid_job_state",
            format!("cannot resume job `{id}` in status `{}`", guard.status),
        )
        .into_response();
    }
    guard.status = "running".to_owned();
    guard.phase = "training".to_owned();
    guard.phase_detail = Some("Resumed training…".to_owned());
    entry.value().pause_ctrl.resume();
    let _ = entry.value().events.send(TrainJobEvent::Resumed);
    drop(guard);
    Json(serde_json::json!({ "jobId": id, "status": "running" })).into_response()
}

/// `GET /v1/train/jobs/{id}/events` — live SSE stream of [`TrainJobEvent`].
pub(in crate::train) async fn train_job_events(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "job id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(entry) = mgr.jobs.get(&id) else {
        return TrainApiError::not_found(format!("training job `{id}` not found")).into_response();
    };
    let rx = entry.value().events.subscribe();
    let shutdown_rx = state.shutdown.subscribe();
    let event_stream = stream::unfold(
        (rx, shutdown_rx, false),
        |(mut rx, mut shutdown, done)| async move {
            if done {
                return None;
            }
            tokio::select! {
                _ = wait_shutdown_rx(&mut shutdown) => None,
                recv = rx.recv() => match recv {
                    Ok(ev) => {
                        let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                        let is_done = matches!(ev, TrainJobEvent::Completed { .. });
                        let item = Ok::<Event, Infallible>(Event::default().data(data));
                        Some((item, (rx, shutdown, is_done)))
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        Some((Ok(Event::default().comment("lagged")), (rx, shutdown, false)))
                    }
                    Err(broadcast::error::RecvError::Closed) => None,
                }
            }
        },
    );
    Sse::new(event_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
        .into_response()
}
