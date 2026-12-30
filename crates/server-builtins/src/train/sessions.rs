//! HTTP/SSE handlers for the 7-primitive interactive Trainer Session API (`/v1/train/sessions/*`).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, convert::Infallible, sync::Arc, thread, time::Duration};

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use tensa_core::Backend;
use tensa_lm_train::{CausalLmModel, CausalLoraConfig, CausalLoraTrainer, LoraTarget, SplitMix64};
use tensa_server::{TensaServerState, wait_shutdown_rx};
use tokio::sync::{broadcast, mpsc, oneshot};
use uuid::Uuid;

use super::{
    manager::SessionHandle,
    session_actor::{SessionActorState, TrainCommand},
    types::{
        ACTOR_QUEUE_CAPACITY, CreateSessionRequest, EVENT_CHANNEL_CAPACITY, ExportPeftRequest,
        ForwardBackwardRequest, ForwardRequest, LoadStateRequest, OptimStepRequest,
        RestoreSnapshotRequest, SampleRequest, SaveStateRequest, SnapshotRequest, TrainApiError,
        now_unix_s, parse_quant_mode, resolve_model_path_async, resolve_output_dir,
        validate_identifier,
    },
};

fn lookup_session(state: &TensaServerState, id: &str) -> Result<SessionHandle, TrainApiError> {
    validate_identifier(id, "session id")?;
    crate::train_manager(state)
        .sessions
        .get(id)
        .map(|e| e.value().clone())
        .ok_or_else(|| TrainApiError::not_found(format!("training session `{id}` not found")))
}

/// `POST /v1/train/sessions`
#[allow(clippy::cast_precision_loss)]
pub(super) async fn create_session(
    State(state): State<TensaServerState>,
    Json(req): Json<CreateSessionRequest>,
) -> Response {
    // Reserve a GPU session slot atomically *before* validating/loading model weights so
    // concurrent requests can never oversubscribe GPU memory.
    let Ok(slot_permit) =
        Arc::clone(&crate::train_manager(&state).session_slots).try_acquire_owned()
    else {
        return TrainApiError::capacity(format!(
            "active training session limit ({}) reached; delete an existing session first",
            crate::train_manager(&state).config.max_sessions
        ))
        .into_response();
    };

    let quant = match parse_quant_mode(&req.quant, req.group_size) {
        Ok(q) => q,
        Err(e) => return e.into_response(),
    };
    let model_dir = match resolve_model_path_async(
        &req.model,
        &crate::train_manager(&state).config.allowed_model_roots,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let resume_dir = match &req.resume_dir {
        Some(raw) => match resolve_output_dir(
            raw,
            "resumeDir",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => Some(p),
            Err(e) => return e.into_response(),
        },
        None => None,
    };

    let targets = if req.targets.is_empty() {
        LoraTarget::all()
    } else {
        req.targets.clone()
    };
    let alpha = req.alpha.unwrap_or((req.rank * 2) as f32);
    let lora_cfg = CausalLoraConfig {
        rank: req.rank,
        alpha,
        targets,
        layer_range: req.layer_range,
        weight_decay: req.weight_decay,
        grad_clip_norm: req.grad_clip_norm,
        lora_plus_b_lr_ratio: req.lora_plus,
        optimizer_8bit: req.optim_8bit,
        seed: req.seed,
        ..CausalLoraConfig::default()
    };
    if !lora_cfg.weight_decay.is_finite() || lora_cfg.weight_decay < 0.0 {
        return TrainApiError::bad_request("weightDecay must be finite and >= 0").into_response();
    }
    if !lora_cfg.grad_clip_norm.is_finite() {
        return TrainApiError::bad_request("gradClipNorm must be finite").into_response();
    }

    let session_id = format!("trn_{}", Uuid::new_v4().simple());
    let created_at_unix_s = now_unix_s();
    let reclaimed_inference = state.models.unload_all_idle().await;
    if reclaimed_inference > 0 {
        tracing::info!(
            reclaimed_inference,
            "unloaded idle inference models before creating interactive training session"
        );
    }
    let (cmd_tx, cmd_rx) = mpsc::channel(ACTOR_QUEUE_CAPACITY);
    let (event_tx, _event_rx) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
    let (init_tx, init_rx) = oneshot::channel();

    let sid_clone = session_id.clone();
    let model_path_str = model_dir.display().to_string();
    let model_path_for_handle = model_path_str.clone();
    let event_tx_clone = event_tx.clone();
    let seed = req.seed;

    let spawn_res = thread::Builder::new()
        .name(format!("tensa-train-{sid_clone}"))
        .spawn(move || {
            let init = (|| -> Result<SessionActorState<tensa::DefaultBackend>, TrainApiError> {
                let backend = Arc::new(
                    tensa::DefaultBackend::open()
                        .map_err(|e| TrainApiError::internal(format!("GPU init failed: {e}")))?,
                );
                let device_name = backend.device_name().to_owned();
                let model = Arc::new(CausalLmModel::load_with_quant(
                    Arc::clone(&backend),
                    &model_dir,
                    quant,
                )?);
                let mut trainer = CausalLoraTrainer::new(model, lora_cfg)?;
                let mut rng = SplitMix64::new(seed);
                if let Some(ref rdir) = resume_dir {
                    let meta = trainer.load_state(rdir)?;
                    rng = SplitMix64::from_state(meta.rng_state);
                }
                let actor = SessionActorState {
                    session_id: sid_clone,
                    model_path: model_path_str,
                    device_name,
                    created_at_unix_s,
                    trainer,
                    sampler: None,
                    snapshots: BTreeMap::new(),
                    rng,
                    accumulated_micro_batches: 0,
                    last_seq: None,
                    last_seq_cache: None,
                    events: event_tx_clone,
                };
                actor.emit(
                    "session_created",
                    serde_json::json!({
                        "modelPath": actor.model_path,
                        "trainableParams": actor.trainer.trainable_param_count(),
                    }),
                );
                Ok(actor)
            })();

            match init {
                Ok(actor) => {
                    let info = actor.info();
                    let _ = init_tx.send(Ok(info));
                    actor.run_loop(cmd_rx);
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                }
            }
        });

    if let Err(err) = spawn_res {
        return TrainApiError::internal(format!("failed to spawn training worker thread: {err}"))
            .into_response();
    }

    match init_rx.await {
        Ok(Ok(info)) => {
            crate::train_manager(&state).sessions.insert(
                session_id,
                SessionHandle {
                    tx: cmd_tx,
                    events: event_tx,
                    model_path: model_path_for_handle,
                    _slot_permit: Arc::new(slot_permit),
                },
            );
            (StatusCode::CREATED, Json(info)).into_response()
        }
        Ok(Err(err)) => err.into_response(),
        Err(_) => TrainApiError::internal("training worker terminated during initialization")
            .into_response(),
    }
}

pub(super) async fn list_sessions(State(state): State<TensaServerState>) -> Response {
    let handles: Vec<(String, SessionHandle)> = crate::train_manager(&state)
        .sessions
        .iter()
        .map(|e| (e.key().clone(), e.value().clone()))
        .collect();
    let mut infos = Vec::with_capacity(handles.len());
    for (_id, handle) in handles {
        if let Ok(info) = handle.call(|reply| TrainCommand::Info { reply }).await {
            infos.push(info);
        }
    }
    infos.sort_by_key(|i| i.created_at_unix_s);
    Json(serde_json::json!({
        "sessions": infos,
        "maxSessions": crate::train_manager(&state).config.max_sessions,
    }))
    .into_response()
}

/// `GET /v1/train/sessions/{id}`
pub(super) async fn get_session(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle.call(|reply| TrainCommand::Info { reply }).await {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `DELETE /v1/train/sessions/{id}`
pub(super) async fn delete_session(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "session id") {
        return e.into_response();
    }
    let Some((_, handle)) = crate::train_manager(&state).sessions.remove(&id) else {
        return TrainApiError::not_found(format!("training session `{id}` not found"))
            .into_response();
    };
    handle.shutdown().await;
    Json(serde_json::json!({
        "deleted": true,
        "sessionId": id,
    }))
    .into_response()
}

/// `GET /v1/train/sessions/{id}/events`
pub(super) async fn session_events(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    let rx = handle.events.subscribe();
    let shutdown_rx = state.shutdown.subscribe();

    let event_stream = stream::unfold((rx, shutdown_rx), |(mut rx, mut shutdown_rx)| async move {
        tokio::select! {
            () = wait_shutdown_rx(&mut shutdown_rx) => None,
            res = rx.recv() => match res {
                Ok(ev) => {
                    let payload = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                    let sse_ev = Event::default().event(ev.kind).data(payload);
                    Some((Ok::<Event, Infallible>(sse_ev), (rx, shutdown_rx)))
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    let sse_ev = Event::default().event("lagged").data("{}");
                    Some((Ok::<Event, Infallible>(sse_ev), (rx, shutdown_rx)))
                }
                Err(broadcast::error::RecvError::Closed) => None,
            }
        }
    });

    Sse::new(event_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

/// `POST /v1/train/sessions/{id}/forward`
pub(super) async fn session_forward(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<ForwardRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::Forward { req, reply })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/forward_backward`
pub(super) async fn session_forward_backward(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<ForwardBackwardRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::ForwardBackward { req, reply })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/optim_step`
pub(super) async fn session_optim_step(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<OptimStepRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::OptimStep { req, reply })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/sample`
pub(super) async fn session_sample(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<SampleRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::Sample { req, reply })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/snapshot`
pub(super) async fn session_snapshot(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<SnapshotRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::Snapshot {
            name: req.name,
            reply,
        })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/restore`
pub(super) async fn session_restore(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<RestoreSnapshotRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::RestoreSnapshot {
            name: req.name,
            reply,
        })
        .await
    {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `DELETE /v1/train/sessions/{id}/snapshots/{name}`
pub(super) async fn session_delete_snapshot(
    State(state): State<TensaServerState>,
    Path((id, name)): Path<(String, String)>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::DeleteSnapshot { name, reply })
        .await
    {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/save_state`
pub(super) async fn session_save_state(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<SaveStateRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::SaveState {
            out_dir,
            epoch: req.epoch,
            data_cursor: req.data_cursor,
            reply,
        })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/load_state`
pub(super) async fn session_load_state(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<LoadStateRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    let ckpt_dir = match resolve_output_dir(
        &req.checkpoint_dir,
        "checkpointDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        true,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    match handle
        .call(|reply| TrainCommand::LoadState {
            checkpoint_dir: ckpt_dir,
            reply,
        })
        .await
    {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/train/sessions/{id}/export`
pub(super) async fn session_export(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<ExportPeftRequest>,
) -> Response {
    let handle = match lookup_session(&state, &id) {
        Ok(h) => h,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let digest = req.prompt_digest.unwrap_or_else(|| {
        blake3::hash(handle.model_path.as_bytes())
            .to_hex()
            .to_string()
    });
    match handle
        .call(|reply| TrainCommand::ExportPeft {
            out_dir,
            prompt_digest: digest,
            reply,
        })
        .await
    {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => e.into_response(),
    }
}
