//! Full-duplex WebSocket session loop and dedicated blocking GPU worker for `WS
//! /v1/realtime/llada3`.

use std::sync::{Arc, atomic::Ordering};

use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    response::Response,
};
use futures_util::StreamExt as _;
use tensa_llada3_live::{
    DUPLEX_CHUNK_SAMPLES, FullDuplexConfig, INPUT_SAMPLE_RATE, OUTPUT_SAMPLE_RATE,
};
use tensa_runtime::AcquireOptions;
use tokio::sync::mpsc;
use tracing::warn;

use super::{
    ClientWsMessage, Llada3LiveRouterState, LoadedLlada3Live, ServerWsMessage,
    audio::{build_session_config, decode_pcm_f32_chunk, map_event},
};

/// Maximum delegation feedback text length (4 KiB).
const MAX_DELEGATION_TEXT_BYTES: usize = 4096;

/// Maximum accepted WebSocket text frame size before JSON parsing (128 KiB).
const MAX_WS_FRAME_BYTES: usize = 128 * 1024;

/// Maximum delegation result token count accepted per message.
const MAX_DELEGATION_TOKENS: usize = 2048;

enum WorkerCmd {
    Configure(Box<FullDuplexConfig>),
    AudioChunk(Vec<f32>),
    BargeIn,
    DelegationResult(Vec<u32>),
    DelegationFeedback(String),
}

pub(super) async fn ws_llada3_realtime(
    ws: WebSocketUpgrade,
    State(state): State<Llada3LiveRouterState>,
) -> Response {
    ws.on_upgrade(move |socket| handle_ws_session(socket, state))
}

async fn handle_ws_session(mut socket: WebSocket, state: Llada3LiveRouterState) {
    let guard = match state
        .models
        .acquire(&state.model_id, AcquireOptions::default())
        .await
    {
        Ok(g) => g,
        Err(e) => {
            let _ = send_ws_json(
                &mut socket,
                &ServerWsMessage::Error {
                    message: e.to_string(),
                },
            )
            .await;
            return;
        }
    };
    let Some(loaded) = guard.downcast_ref::<LoadedLlada3Live>() else {
        let _ = send_ws_json(
            &mut socket,
            &ServerWsMessage::Error {
                message: "loaded model mismatch for llada3-live".to_owned(),
            },
        )
        .await;
        return;
    };

    // Instantiate a fresh, isolated per-connection FullDuplexSession sharing immutable weights.
    let bundle = loaded.bundle();
    let decode_mode = loaded.decode_mode();
    let precision = loaded.precision();
    let vocab_limit = bundle.thinker_config().vocab_size as u32;
    let speakers: Vec<String> = bundle.talker_config().speakers.keys().cloned().collect();
    let default_speaker = bundle.talker_config().default_speaker.clone();
    let default_system_prompt = bundle.thinker_config().duplex.system_prompt.clone();

    let bundle_init = Arc::clone(&bundle);
    let init_res = tokio::task::spawn_blocking(move || {
        let mut cfg = FullDuplexConfig::default();
        cfg.decode_mode = decode_mode;
        bundle_init.create_session(cfg)
    })
    .await;
    let mut session = match init_res {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            let _ = send_ws_json(
                &mut socket,
                &ServerWsMessage::Error {
                    message: e.to_string(),
                },
            )
            .await;
            return;
        }
        Err(e) => {
            warn!(error = %e, "llada3-live session init task panicked");
            return;
        }
    };

    let ready_msg = ServerWsMessage::SessionReady {
        model: state.model_id.clone(),
        precision: format!("{precision:?}"),
        decode_mode: format!("{decode_mode:?}"),
        speakers: speakers.clone(),
        default_speaker: default_speaker.clone(),
        default_system_prompt: default_system_prompt.clone(),
        sample_rate_in: INPUT_SAMPLE_RATE,
        sample_rate_out: OUTPUT_SAMPLE_RATE,
        chunk_samples: DUPLEX_CHUNK_SAMPLES,
    };
    if send_ws_json(&mut socket, &ready_msg).await.is_err() {
        return;
    }

    let cancel_slot = Arc::new(std::sync::Mutex::new(session.cancel_handle()));
    let cancel_slot_worker = Arc::clone(&cancel_slot);
    let (cmd_tx, mut cmd_rx) = mpsc::channel::<WorkerCmd>(8);
    let (ev_tx, mut ev_rx) = mpsc::channel::<ServerWsMessage>(32);

    let model_id_worker = state.model_id.clone();
    let precision_str = format!("{precision:?}");

    // Dedicated blocking GPU worker owns this connection's isolated session exclusively.
    let worker = tokio::task::spawn_blocking(move || {
        while let Some(cmd) = cmd_rx.blocking_recv() {
            match cmd {
                WorkerCmd::Configure(new_cfg) => {
                    let new_cfg = *new_cfg;
                    let mode_str = format!("{:?}", new_cfg.decode_mode);
                    match bundle.create_session(new_cfg) {
                        Ok(new_sess) => {
                            if let Ok(mut guard) = cancel_slot_worker.lock() {
                                *guard = new_sess.cancel_handle();
                            }
                            session = new_sess;
                            let _ = ev_tx.blocking_send(ServerWsMessage::SessionReady {
                                model: model_id_worker.clone(),
                                precision: precision_str.clone(),
                                decode_mode: mode_str,
                                speakers: speakers.clone(),
                                default_speaker: default_speaker.clone(),
                                default_system_prompt: default_system_prompt.clone(),
                                sample_rate_in: INPUT_SAMPLE_RATE,
                                sample_rate_out: OUTPUT_SAMPLE_RATE,
                                chunk_samples: DUPLEX_CHUNK_SAMPLES,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::AudioChunk(pcm) => {
                    let mut closed = false;
                    let res = session.step_audio_chunk_400ms_stream(&pcm, |ev| {
                        if !closed && ev_tx.blocking_send(map_event(ev)).is_err() {
                            closed = true;
                        }
                    });
                    if closed {
                        return;
                    }
                    if let Err(e) = res {
                        let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                            message: e.to_string(),
                        });
                    }
                }
                WorkerCmd::BargeIn => {
                    let old_ep = session.utterance_epoch();
                    match session.trigger_barge_in() {
                        Ok(new_ep) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::BargeInCancelled {
                                cancelled_epoch: old_ep,
                                new_epoch: new_ep,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::DelegationResult(tokens) => {
                    if let Err(e) = session.inject_delegation_result(&tokens) {
                        let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                            message: e.to_string(),
                        });
                    }
                }
                WorkerCmd::DelegationFeedback(text) => {
                    if let Err(e) = session.inject_delegation_feedback(&text) {
                        let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                            message: e.to_string(),
                        });
                    }
                }
            }
        }
    });

    // Full-duplex async loop: immediately signals `cancel_flag` on BargeIn even while GPU worker
    // is mid-chunk!
    loop {
        tokio::select! {
            maybe_out = ev_rx.recv() => {
                let Some(out_msg) = maybe_out else {
                    break;
                };
                if send_ws_json(&mut socket, &out_msg).await.is_err() {
                    break;
                }
            }
            maybe_in = socket.next() => {
                let Some(Ok(msg)) = maybe_in else {
                    break;
                };
                let Message::Text(text) = msg else {
                    continue;
                };
                if text.len() > MAX_WS_FRAME_BYTES {
                    let _ = send_ws_json(
                        &mut socket,
                        &ServerWsMessage::Error {
                            message: format!(
                                "WebSocket frame size {} exceeds max {MAX_WS_FRAME_BYTES} bytes",
                                text.len()
                            ),
                        },
                    )
                    .await;
                    continue;
                }
                let parsed: ClientWsMessage = match serde_json::from_str(&text) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = send_ws_json(
                            &mut socket,
                            &ServerWsMessage::Error {
                                message: format!("invalid JSON message: {e}"),
                            },
                        )
                        .await;
                        continue;
                    }
                };
                match parsed {
                    ClientWsMessage::Configure {
                        decode_mode: dm,
                        speaker,
                        language,
                        system_prompt,
                    } => {
                        match build_session_config(
                            decode_mode,
                            dm.as_deref(),
                            speaker.as_deref(),
                            language.as_deref(),
                            system_prompt.as_deref(),
                        ) {
                            Ok(new_cfg) => {
                                if cmd_tx
                                    .send(WorkerCmd::Configure(Box::new(new_cfg)))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            Err(message) => {
                                let _ = send_ws_json(&mut socket, &ServerWsMessage::Error { message }).await;
                            }
                        }
                    }
                    ClientWsMessage::AudioChunk { pcm_f32_b64 } => {
                        match decode_pcm_f32_chunk(&pcm_f32_b64) {
                            Ok(pcm) => {
                                if cmd_tx.send(WorkerCmd::AudioChunk(pcm)).await.is_err() {
                                    break;
                                }
                            }
                            Err(message) => {
                                let _ = send_ws_json(&mut socket, &ServerWsMessage::Error { message }).await;
                            }
                        }
                    }
                    ClientWsMessage::BargeIn => {
                        // Signal cooperative cancellation immediately before queueing state reset.
                        if let Ok(guard) = cancel_slot.lock() {
                            guard.store(true, Ordering::Release);
                        }
                        if cmd_tx.send(WorkerCmd::BargeIn).await.is_err() {
                            break;
                        }
                    }
                    ClientWsMessage::DelegationResult { token_ids } => {
                        if token_ids.len() > MAX_DELEGATION_TOKENS {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation token_ids length {} exceeds max {MAX_DELEGATION_TOKENS}",
                                        token_ids.len()
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if let Some(&bad) = token_ids.iter().find(|&&id| id >= vocab_limit) {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation token_id {bad} exceeds vocab_size {vocab_limit}"
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if cmd_tx.send(WorkerCmd::DelegationResult(token_ids)).await.is_err() {
                            break;
                        }
                    }
                    ClientWsMessage::DelegationFeedback { text } => {
                        if text.len() > MAX_DELEGATION_TEXT_BYTES {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation feedback text exceeds {MAX_DELEGATION_TEXT_BYTES} bytes"
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if cmd_tx.send(WorkerCmd::DelegationFeedback(text)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    }

    if let Ok(guard) = cancel_slot.lock() {
        guard.store(true, Ordering::Release);
    }
    drop(cmd_tx);
    let _ = worker.await;
    drop(guard);
}

async fn send_ws_json(socket: &mut WebSocket, msg: &ServerWsMessage) -> Result<(), ()> {
    let payload = serde_json::to_string(msg).map_err(|_| ())?;
    socket
        .send(Message::Text(payload.into()))
        .await
        .map_err(|_| ())
}
