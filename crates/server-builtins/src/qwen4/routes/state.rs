//! Private hybrid-state management API:
//! - `POST /v1/state/snapshot` — prefill context once into a resident `HybridModelCache` handle
//!   (optionally persisting directly to NVMe via `saveAs`)
//! - `POST /v1/state/{id}/save` — atomically persist a resident handle to NVMe
//! - `POST /v1/state/load` — sub-second load of a persisted NVMe snapshot (read-only CoW base)
//! - `GET  /v1/state/saved` — list persisted NVMe KV snapshots on disk
//! - `DELETE /v1/state/saved/{name}` — delete a persisted NVMe KV snapshot from disk
//! - `POST /v1/state/fork` — O(1) zero-copy CoW fork of DeltaNet + PLE + QSA state into N branches
//! - `GET  /v1/state` — list resident state handles
//! - `DELETE /v1/state/{id}` — evict a state handle immediately

use axum::{
    Json,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
};
use serde::Deserialize;
use serde_json::json;
use tensa_qwen4::{
    core::{ChatMessage, MAX_CHAT_MESSAGES, ReasoningEffort, StateId, ToolDefinition},
    engine::{
        default_snapshot_dir, delete_cache_snapshot, list_cache_snapshots, validate_snapshot_name,
    },
};
use tokio::task;

use crate::qwen4::{
    AppState,
    actor::ActorCommand,
    middleware::ApiError,
    parse_keep_alive_header,
    routes::{acquire_request_guard, ask_actor, encode_raw_prompt, prepare_prompt_and_guidance},
};

#[derive(Debug, Deserialize)]
pub(crate) struct SnapshotRequest {
    #[serde(default)]
    state_id: Option<StateId>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Vec<ToolDefinition>,
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
    /// When `true`, also seed the automatic prefix cache (`SystemHeader`) with this snapshot so
    /// plain (non-`state_id`) requests with the same header hit it immediately. Defaults to
    /// `false` (state-pool-only semantics, avoiding the extra GPU clone). Callers must pass the
    /// same `model` / `reasoning_effort` as subsequent plain requests so rendered header tokens
    /// match exactly.
    #[serde(default, alias = "shareToPrefixCache")]
    share_to_prefix_cache: bool,
    /// Optional persistent NVMe snapshot name to save immediately after prefilling.
    #[serde(default, alias = "saveAs")]
    save_as: Option<String>,
    /// Whether to overwrite an existing persisted snapshot when `save_as` is set.
    #[serde(default)]
    overwrite: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct SaveSnapshotRequest {
    name: String,
    #[serde(default)]
    overwrite: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct LoadSnapshotRequest {
    name: String,
    #[serde(default, alias = "stateId")]
    state_id: Option<StateId>,
    #[serde(default, alias = "shareToPrefixCache")]
    share_to_prefix_cache: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ForkRequest {
    state_id: StateId,
    #[serde(default = "default_fork_count")]
    count: usize,
}

const fn default_fork_count() -> usize {
    1
}

/// `POST /v1/state/snapshot`: prefills a prompt or message prefix once into a resident handle.
pub(crate) async fn snapshot_state(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<SnapshotRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    if req.messages.len() > MAX_CHAT_MESSAGES {
        return Err(ApiError::bad_request(format!(
            "messages length must be <= {MAX_CHAT_MESSAGES}"
        )));
    }
    if req.prompt.is_none() && req.messages.is_empty() {
        return Err(ApiError::bad_request(
            "either `prompt` or non-empty `messages` is required",
        ));
    }

    if let Some(ref snap_name) = req.save_as {
        validate_snapshot_name(snap_name).map_err(|e| ApiError::bad_request(e.to_string()))?;
    }

    // N2 (`clade:REV-57`): acquire concurrency permit BEFORE large-prompt tokenization.
    let (cancel, mut _guard) = acquire_request_guard(&state)?;

    let cfg = state.config.load();
    let tokenizer = state.tokenizer().await?;
    let token_ids = if let Some(raw_prompt) = req.prompt {
        if raw_prompt.is_empty() {
            return Err(ApiError::bad_request("prompt must be non-empty"));
        }
        encode_raw_prompt(&tokenizer, raw_prompt, "snapshot tokenization").await?
    } else {
        let effort = req.reasoning_effort.unwrap_or_else(|| {
            req.model
                .as_deref()
                .and_then(|m| cfg.resolve_alias(m))
                .map_or(ReasoningEffort::Low, |a| a.reasoning_effort)
        });
        let (encoded, _) = prepare_prompt_and_guidance(
            &tokenizer,
            None,
            req.messages,
            req.tools,
            effort,
            false,
            false,
            None,
        )
        .await?;
        encoded.token_ids
    };

    if token_ids.is_empty() {
        return Err(ApiError::bad_request("encoded prompt is empty"));
    }
    // P7 (`clade:REV-57`): reject snapshots exceeding max_context_tokens.
    if token_ids.len() > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "snapshot prompt ({} tokens) exceeds max_context_tokens ({})",
            token_ids.len(),
            cfg.max_context_tokens
        )));
    }

    let (actor, lease) = state.acquire_actor(keep_alive).await?;
    _guard.attach_lease(lease);

    let res = ask_actor(
        &actor,
        |reply| ActorCommand::Snapshot {
            requested_id: req.state_id,
            token_ids,
            share_to_prefix_cache: req.share_to_prefix_cache,
            save_as: req.save_as,
            overwrite: req.overwrite,
            cancel,
            reply,
        },
        "actor dropped snapshot reply",
    )
    .await?
    .map_err(ApiError::internal)?;

    Ok((StatusCode::CREATED, Json(res)))
}

/// `POST /v1/state/fork`: zero-copy CoW forks a resident hybrid state into `1..=16` branches.
pub(crate) async fn fork_state(
    State(state): State<AppState>,
    Json(req): Json<ForkRequest>,
) -> Result<impl IntoResponse, ApiError> {
    if req.count == 0 || req.count > 16 {
        return Err(ApiError::bad_request("count must be within 1..=16"));
    }

    let (actor, _lease) = state.acquire_actor(None).await?;
    let res = ask_actor(
        &actor,
        |reply| ActorCommand::Fork {
            source_id: req.state_id,
            count: req.count,
            reply,
        },
        "actor dropped fork reply",
    )
    .await?
    .map_err(ApiError::not_found)?;

    Ok((StatusCode::CREATED, Json(res)))
}

/// `GET /v1/state`: lists all resident state handles in the LRU pool.
pub async fn list_states(State(state): State<AppState>) -> Result<impl IntoResponse, ApiError> {
    let Some((actor, _lease)) = state.try_actor_if_loaded() else {
        return Ok(Json(json!({ "states": [] })));
    };
    let states = ask_actor(
        &actor,
        |reply| ActorCommand::ListStates { reply },
        "actor dropped list reply",
    )
    .await?;
    Ok(Json(json!({ "states": states })))
}

fn resolve_loaded_state_actor(
    state: &AppState,
    raw_id: String,
) -> Result<
    (
        StateId,
        crate::qwen4::actor::ActorHandle,
        Option<tensa_runtime::ModelLease>,
    ),
    ApiError,
> {
    let state_id = StateId::parse(raw_id).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let Some((actor, lease)) = state.try_actor_if_loaded() else {
        return Err(ApiError::not_found(format!("state `{state_id}` not found")));
    };
    Ok((state_id, actor, lease))
}

fn snapshot_dir(state: &AppState) -> std::path::PathBuf {
    state
        .config
        .load()
        .qwen4_kv_snapshot_dir
        .clone()
        .unwrap_or_else(default_snapshot_dir)
}

/// `DELETE /v1/state/{id}`: evicts a state handle and immediately frees its GPU buffers.
pub async fn delete_state(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let (state_id, actor, _lease) = resolve_loaded_state_actor(&state, raw_id)?;
    let removed = ask_actor(
        &actor,
        |reply| ActorCommand::DeleteState {
            state_id: state_id.clone(),
            reply,
        },
        "actor dropped delete reply",
    )
    .await?;
    if removed {
        Ok(Json(
            json!({ "deleted": true, "stateId": state_id.as_str() }),
        ))
    } else {
        Err(ApiError::not_found(format!("state `{state_id}` not found")))
    }
}

fn map_snapshot_err(msg: String) -> ApiError {
    if msg.contains("not found") {
        ApiError::not_found(msg)
    } else if msg.contains("already exists")
        || msg.contains("fingerprint")
        || msg.contains("unsupported")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

/// `POST /v1/state/{id}/save`: atomically persists a resident hybrid state handle to NVMe.
pub(crate) async fn save_state_snapshot(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    Json(req): Json<SaveSnapshotRequest>,
) -> Result<impl IntoResponse, ApiError> {
    validate_snapshot_name(&req.name).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let (state_id, actor, _lease) = resolve_loaded_state_actor(&state, raw_id)?;
    let res = ask_actor(
        &actor,
        |reply| ActorCommand::SaveSnapshot {
            state_id,
            name: req.name,
            overwrite: req.overwrite,
            reply,
        },
        "actor dropped save snapshot reply",
    )
    .await?
    .map_err(map_snapshot_err)?;
    Ok((StatusCode::CREATED, Json(res)))
}

/// `POST /v1/state/load`: mounts a persisted NVMe KV snapshot into a resident state handle.
pub(crate) async fn load_state_snapshot(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<LoadSnapshotRequest>,
) -> Result<impl IntoResponse, ApiError> {
    validate_snapshot_name(&req.name).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let (actor, _lease) = state
        .acquire_actor(parse_keep_alive_header(&headers))
        .await?;
    let res = ask_actor(
        &actor,
        |reply| ActorCommand::LoadSnapshot {
            name: req.name,
            requested_id: req.state_id,
            share_to_prefix_cache: req.share_to_prefix_cache,
            reply,
        },
        "actor dropped load snapshot reply",
    )
    .await?
    .map_err(map_snapshot_err)?;
    Ok((StatusCode::CREATED, Json(res)))
}

/// `GET /v1/state/saved`: lists persisted NVMe KV snapshots on disk (works even while model is
/// idle).
pub(crate) async fn list_saved_snapshots(
    State(state): State<AppState>,
) -> Result<impl IntoResponse, ApiError> {
    if let Some((actor, _lease)) = state.try_actor_if_loaded() {
        let snapshots = ask_actor(
            &actor,
            |reply| ActorCommand::ListSavedSnapshots { reply },
            "actor dropped list saved snapshots reply",
        )
        .await?
        .map_err(ApiError::internal)?;
        return Ok(Json(json!({ "snapshots": snapshots })));
    }
    let dir = snapshot_dir(&state);
    let snapshots = task::spawn_blocking(move || list_cache_snapshots(&dir, None))
        .await
        .map_err(|e| ApiError::internal(format!("list snapshots task failed: {e}")))?
        .map_err(|e| ApiError::internal(e.to_string()))?;
    Ok(Json(json!({ "snapshots": snapshots })))
}

/// `DELETE /v1/state/saved/{name}`: deletes a persisted NVMe KV snapshot directory from disk.
pub(crate) async fn delete_saved_snapshot(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    validate_snapshot_name(&name).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let (dir, name_for_task) = (snapshot_dir(&state), name.clone());
    let removed = task::spawn_blocking(move || delete_cache_snapshot(&dir, &name_for_task))
        .await
        .map_err(|e| ApiError::internal(format!("delete snapshot task failed: {e}")))?
        .map_err(|e| ApiError::internal(e.to_string()))?;
    if removed {
        Ok(Json(json!({ "deleted": true, "name": name })))
    } else {
        Err(ApiError::not_found(format!("snapshot `{name}` not found")))
    }
}
