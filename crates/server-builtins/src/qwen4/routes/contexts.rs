//! Explicit context cache governance API (`clade:DES-476` P5):
//! - `GET    /v1/contexts`              — inspect resident prefix-cache contexts and pin budget
//! - `POST   /v1/contexts/{id}/pin`     — pin a context (optional TTL) within `PIN_MAX_FRAC = 0.50`
//! - `POST   /v1/contexts/{id}/unpin`   — release a pin immediately
//! - `POST   /v1/contexts/{id}/offload` — persist context to NVMe snapshot and free GPU RAM
//! - `DELETE /v1/contexts/{id}`         — evict context immediately (even if pinned)

use std::time::Duration;

use axum::{
    Json,
    extract::{Path, State},
    response::IntoResponse,
};
use serde::Deserialize;
use serde_json::json;
use tensa_qwen4::engine::validate_snapshot_name;
use tokio::sync::oneshot;

use crate::qwen4::{
    AppState,
    actor::{ActorCommand, ContextListResponse, ContextOpError},
    middleware::ApiError,
};

/// Maximum caller-requested pin TTL (`24` hours).
const MAX_PIN_TTL_SECS: u64 = 86_400;

#[derive(Debug, Default, Deserialize)]
pub(crate) struct PinContextRequest {
    #[serde(default, alias = "ttlSeconds")]
    ttl_seconds: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct OffloadContextRequest {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    overwrite: bool,
}

fn validate_context_id(raw: &str) -> Result<String, ApiError> {
    if raw.is_empty()
        || raw.len() > 64
        || !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ApiError::bad_request(
            "context id must be 1..=64 ASCII alphanumeric, '-' or '_' characters",
        ));
    }
    Ok(raw.to_owned())
}

fn map_context_err(err: ContextOpError) -> ApiError {
    match err {
        ContextOpError::NotFound(msg) => ApiError::not_found(msg),
        ContextOpError::BadRequest(msg) | ContextOpError::PinBudgetExceeded(msg) => {
            ApiError::bad_request(msg)
        }
        ContextOpError::Internal(msg) => ApiError::internal(msg),
    }
}

/// `GET /v1/contexts`: lists all resident prefix-cache contexts and pin budget usage.
pub(crate) async fn list_contexts(
    State(state): State<AppState>,
) -> Result<impl IntoResponse, ApiError> {
    let Some((actor, _lease)) = state.try_actor_if_loaded() else {
        return Ok(Json(ContextListResponse {
            contexts: Vec::new(),
            total_tokens: 0,
            max_tokens: 0,
            pinned_tokens: 0,
            max_pinned_tokens: 0,
            pin_max_frac: 0.5,
        }));
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    actor
        .send(ActorCommand::ListContexts { reply: reply_tx })
        .await
        .map_err(ApiError::internal)?;
    let list = reply_rx
        .await
        .map_err(|_| ApiError::internal("actor dropped list contexts reply"))?;
    Ok(Json(list))
}

/// `POST /v1/contexts/{id}/pin`: pins a resident context within the hard 50% `PIN_MAX_FRAC` cap.
pub(crate) async fn pin_context(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    body: Option<Json<PinContextRequest>>,
) -> Result<impl IntoResponse, ApiError> {
    let context_id = validate_context_id(&raw_id)?;
    let req = body.map(|Json(v)| v).unwrap_or_default();
    let ttl = match req.ttl_seconds {
        Some(0) => {
            return Err(ApiError::bad_request(
                "ttl_seconds must be within 1..=86400 (omit for indefinite pin)",
            ));
        }
        Some(secs) if secs > MAX_PIN_TTL_SECS => {
            return Err(ApiError::bad_request(format!(
                "ttl_seconds ({secs}) exceeds maximum {MAX_PIN_TTL_SECS}"
            )));
        }
        Some(secs) => Some(Duration::from_secs(secs)),
        None => None,
    };

    let Some((actor, _lease)) = state.try_actor_if_loaded() else {
        return Err(ApiError::not_found(format!(
            "context `{context_id}` not found"
        )));
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    actor
        .send(ActorCommand::PinContext {
            context_id,
            ttl,
            reply: reply_tx,
        })
        .await
        .map_err(ApiError::internal)?;
    let summary = reply_rx
        .await
        .map_err(|_| ApiError::internal("actor dropped pin context reply"))?
        .map_err(map_context_err)?;
    Ok(Json(summary))
}

/// `POST /v1/contexts/{id}/unpin`: releases a pin on a resident context immediately.
pub(crate) async fn unpin_context(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let context_id = validate_context_id(&raw_id)?;
    let Some((actor, _lease)) = state.try_actor_if_loaded() else {
        return Err(ApiError::not_found(format!(
            "context `{context_id}` not found"
        )));
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    actor
        .send(ActorCommand::UnpinContext {
            context_id,
            reply: reply_tx,
        })
        .await
        .map_err(ApiError::internal)?;
    let summary = reply_rx
        .await
        .map_err(|_| ApiError::internal("actor dropped unpin context reply"))?
        .map_err(map_context_err)?;
    Ok(Json(summary))
}

/// `POST /v1/contexts/{id}/offload`: saves a resident context to NVMe and evicts it from GPU RAM.
pub(crate) async fn offload_context(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    body: Option<Json<OffloadContextRequest>>,
) -> Result<impl IntoResponse, ApiError> {
    let context_id = validate_context_id(&raw_id)?;
    let req = body.map(|Json(v)| v).unwrap_or_default();
    let snap_name = req.name.unwrap_or_else(|| context_id.clone());
    validate_snapshot_name(&snap_name).map_err(|e| ApiError::bad_request(e.to_string()))?;

    let Some((actor, _lease)) = state.try_actor_if_loaded() else {
        return Err(ApiError::not_found(format!(
            "context `{context_id}` not found"
        )));
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    actor
        .send(ActorCommand::OffloadContext {
            context_id,
            name: snap_name,
            overwrite: req.overwrite,
            reply: reply_tx,
        })
        .await
        .map_err(ApiError::internal)?;
    let res = reply_rx
        .await
        .map_err(|_| ApiError::internal("actor dropped offload context reply"))?
        .map_err(map_context_err)?;
    Ok(Json(res))
}

/// `DELETE /v1/contexts/{id}`: evicts a resident context immediately (even if pinned).
pub(crate) async fn delete_context(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let context_id = validate_context_id(&raw_id)?;
    let Some((actor, _lease)) = state.try_actor_if_loaded() else {
        return Err(ApiError::not_found(format!(
            "context `{context_id}` not found"
        )));
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    actor
        .send(ActorCommand::DeleteContext {
            context_id: context_id.clone(),
            reply: reply_tx,
        })
        .await
        .map_err(ApiError::internal)?;
    let removed = reply_rx
        .await
        .map_err(|_| ApiError::internal("actor dropped delete context reply"))?;
    if removed {
        Ok(Json(json!({ "deleted": true, "contextId": context_id })))
    } else {
        Err(ApiError::not_found(format!(
            "context `{context_id}` not found"
        )))
    }
}
