//! WebSocket session handlers for `WS /v1/realtime` (full-duplex ATD + Thinker + Talker) and
//! `WS /v1/atd/session` (standalone Audio Turn Detection).

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    response::IntoResponse,
};
use futures_util::{SinkExt as _, StreamExt as _};
use serde::Deserialize;
use tensa_fish_realtime::{
    atd::{AtdSessionOptions, AtdStreamingSession},
    audio_encoder::{feat_extract_output_len, frames_available},
    duplex::{
        ClientEvent, DuplexAction, DuplexSession, ErrorBody, SentenceChunker, ServerEvent,
        TalkerAudioChunk, TalkerStream, WireAudioFormat, decode_wire_audio,
    },
    thinker::{
        FishThinkerModel, GenerateOptions, ParsedToolCall, ThinkerMessage, ThinkerStreamEvent,
        render_thinker_prompt,
    },
};
use tensa_runtime::AcquireOptions;
use tensa_server::host::UpgradeGuard;
use tokio::sync::mpsc;
use tracing::{debug, warn};
use uuid::Uuid;

#[cfg(feature = "cosyvoice3")]
use super::CosyVoice3Talker;
use super::{LoadedFishAtd, LoadedFishThinker, RealtimeRouterState, VoxCpmTalker};
use crate::tts::LoadedVoxCpm;

pub(super) async fn ws_realtime_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<RealtimeRouterState>,
    guard: Option<axum::Extension<UpgradeGuard>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_realtime_ws(socket, state, guard))
}

pub(super) async fn ws_atd_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<RealtimeRouterState>,
    guard: Option<axum::Extension<UpgradeGuard>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_atd_ws(socket, state, guard))
}

async fn send_server_event(
    ws_tx: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    ev: &ServerEvent,
) -> bool {
    match serde_json::to_string(ev) {
        Ok(json) => ws_tx.send(Message::Text(json.into())).await.is_ok(),
        Err(_) => false,
    }
}

struct GenerationOutcome {
    generation_id: u64,
    tool_events: Vec<ServerEvent>,
    tool_calls: Vec<ParsedToolCall>,
}

async fn handle_realtime_ws(
    socket: WebSocket,
    state: RealtimeRouterState,
    guard: Option<axum::Extension<UpgradeGuard>>,
) {
    let shutdown = guard.as_ref().map(|g| g.signal.clone()).unwrap_or_default();
    if shutdown.is_triggered() {
        return;
    }
    let (mut ws_tx, mut ws_rx) = socket.split();

    // Acquire ATD + Thinker + VoxCPM2 atomically as a co-resident composite lease.
    let leases = match state
        .models
        .acquire_composite(
            &[
                state.atd_model_id.as_str(),
                state.thinker_model_id.as_str(),
                state.tts_model_id.as_str(),
            ],
            AcquireOptions::default(),
        )
        .await
    {
        Ok(l) => l,
        Err(err) => {
            let _ = send_server_event(
                &mut ws_tx,
                &ServerEvent::Error {
                    error: ErrorBody {
                        code: "model_unavailable",
                        message: err.to_string(),
                    },
                },
            )
            .await;
            return;
        }
    };

    let Some(atd_loaded) = leases[0].downcast_ref::<LoadedFishAtd>() else {
        return;
    };
    let Some(thinker_loaded) = leases[1].downcast_ref::<LoadedFishThinker>() else {
        return;
    };

    let talker: Arc<dyn TalkerStream> = {
        #[cfg(feature = "cosyvoice3")]
        let resolved: Option<Arc<dyn TalkerStream>> = if let Some(cv3_loaded) =
            leases[2].downcast_ref::<crate::cosyvoice3::LoadedCosyVoice3>()
        {
            Some(Arc::new(CosyVoice3Talker::new(cv3_loaded.handle())))
        } else {
            leases[2]
                .downcast_ref::<LoadedVoxCpm>()
                .map(|v| Arc::new(VoxCpmTalker::new(v.handle())) as Arc<dyn TalkerStream>)
        };
        #[cfg(not(feature = "cosyvoice3"))]
        let resolved: Option<Arc<dyn TalkerStream>> = leases[2]
            .downcast_ref::<LoadedVoxCpm>()
            .map(|v| Arc::new(VoxCpmTalker::new(v.handle())) as Arc<dyn TalkerStream>);

        let Some(talker) = resolved else {
            let _ = send_server_event(
                &mut ws_tx,
                &ServerEvent::Error {
                    error: ErrorBody {
                        code: "wrong_model_type",
                        message: format!(
                            "realtime talker `{}` is neither CosyVoice3 nor VoxCPM2",
                            state.tts_model_id
                        ),
                    },
                },
            )
            .await;
            return;
        };
        talker
    };

    let atd_model = atd_loaded.model();
    let thinker_model = thinker_loaded.model();

    let Ok(mut atd_session) = AtdStreamingSession::new(atd_model, AtdSessionOptions::default())
    else {
        return;
    };

    let (mut duplex, created_ev) = DuplexSession::new(&format!(
        "{}+{}",
        state.thinker_model_id, state.tts_model_id
    ));
    if !send_server_event(&mut ws_tx, &created_ev).await {
        return;
    }

    // Committed multi-turn conversation history for Thinker (exact heard transcripts!).
    let mut history: Vec<ThinkerMessage> = Vec::new();
    let mut pending_user_audio: Option<Vec<f32>> = None;
    let mut pending_tool_calls: Vec<ParsedToolCall> = Vec::new();

    let (talker_tx, mut talker_rx) = mpsc::channel::<TalkerAudioChunk>(32);
    let (gen_done_tx, mut gen_done_rx) = mpsc::channel::<GenerationOutcome>(8);

    let mut closing = std::pin::pin!(shutdown.wait());
    loop {
        tokio::select! {
            () = &mut closing => break,
            Some(chunk) = talker_rx.recv() => {
                for action in duplex.on_talker_chunk(chunk) {
                    if let DuplexAction::SendEvent(ev) = action {
                        commit_history_on_done(&ev, &mut history, &mut pending_user_audio, &mut pending_tool_calls);
                        if !send_server_event(&mut ws_tx, &ev).await {
                            return;
                        }
                    }
                }
            }
            Some(outcome) = gen_done_rx.recv() => {
                pending_tool_calls = outcome.tool_calls;
                for ev in outcome.tool_events {
                    if !send_server_event(&mut ws_tx, &ev).await {
                        return;
                    }
                }
                for action in duplex.on_generation_complete(outcome.generation_id) {
                    if let DuplexAction::SendEvent(ev) = action {
                        commit_history_on_done(&ev, &mut history, &mut pending_user_audio, &mut pending_tool_calls);
                        if !send_server_event(&mut ws_tx, &ev).await {
                            return;
                        }
                    }
                }
            }
            incoming = ws_rx.next() => {
                let Some(Ok(msg)) = incoming else {
                    break;
                };
                let text = match msg {
                    Message::Text(t) => t,
                    Message::Close(_) => break,
                    _ => continue,
                };
                let event: ClientEvent = match serde_json::from_str(&text) {
                    Ok(ev) => ev,
                    Err(err) => {
                        let _ = send_server_event(
                            &mut ws_tx,
                            &ServerEvent::Error {
                                error: ErrorBody {
                                    code: "invalid_event",
                                    message: err.to_string(),
                                },
                            },
                        )
                        .await;
                        continue;
                    }
                };
                match event {
                    ClientEvent::SessionUpdate { session } => {
                        let updated = duplex.apply_update(session);
                        if !send_server_event(&mut ws_tx, &updated).await {
                            return;
                        }
                    }
                    ClientEvent::InputAudioBufferAppend { audio } => {
                        let wire_pcm = match decode_wire_audio(&audio, duplex.input_format()) {
                            Ok(s) => s,
                            Err(msg) => {
                                let _ = send_server_event(
                                    &mut ws_tx,
                                    &ServerEvent::Error {
                                        error: ErrorBody {
                                            code: "invalid_audio",
                                            message: msg,
                                        },
                                    },
                                )
                                .await;
                                continue;
                            }
                        };
                        let (atd_chunks, playout_actions) = duplex.ingest_caller_audio(&wire_pcm);
                        for action in playout_actions {
                            if let DuplexAction::SendEvent(ev) = action {
                                commit_history_on_done(&ev, &mut history, &mut pending_user_audio, &mut pending_tool_calls);
                                if !send_server_event(&mut ws_tx, &ev).await {
                                    return;
                                }
                            }
                        }
                        for pcm_chunk in atd_chunks {
                            let playing = duplex.is_assistant_playing();
                            let step_res = match atd_session.step(&pcm_chunk, playing) {
                                Ok(r) => r,
                                Err(err) => {
                                    warn!(error = %err, "ATD chunk step failed");
                                    continue;
                                }
                            };
                            debug!(
                                chunk = step_res.chunk,
                                token = %step_res.decoded_token,
                                step_ms = step_res.step_ms,
                                "ATD step"
                            );
                            for action in duplex.on_atd_token(step_res.decoded_token) {
                                match action {
                                    DuplexAction::SendEvent(ev) => {
                                        commit_history_on_done(&ev, &mut history, &mut pending_user_audio, &mut pending_tool_calls);
                                        if !send_server_event(&mut ws_tx, &ev).await {
                                            return;
                                        }
                                    }
                                    DuplexAction::StartGeneration {
                                        generation_id,
                                        response_id,
                                        caller_audio_16k,
                                        cancel,
                                    } => {
                                        pending_user_audio = Some(caller_audio_16k.clone());
                                        let mut msgs = build_turn_messages(
                                            duplex.instructions(),
                                            &history,
                                            Some(caller_audio_16k),
                                        );
                                        // Cap history window to keep real-time KV footprint bounded.
                                        if msgs.len() > 24 {
                                            let drain_to = msgs.len() - 20;
                                            let keep_sys = usize::from(matches!(
                                                msgs.first(),
                                                Some(ThinkerMessage::System(_))
                                            ));
                                            msgs.drain(keep_sys..drain_to);
                                        }
                                        spawn_thinker_and_talker(
                                            Arc::clone(&thinker_model),
                                            Arc::clone(&talker),
                                            generation_id,
                                            response_id,
                                            duplex.voice().map(str::to_owned),
                                            msgs,
                                            duplex.tools().to_vec(),
                                            cancel,
                                            talker_tx.clone(),
                                            gen_done_tx.clone(),
                                        );
                                    }
                                    DuplexAction::CancelGeneration { .. } => {}
                                }
                            }
                        }
                    }
                    ClientEvent::InputAudioBufferClear => {}
                    ClientEvent::ConversationItemCreate { item } => {
                        if item.get("type").and_then(serde_json::Value::as_str)
                            == Some("function_call_output")
                            && let Some(output) =
                                item.get("output").and_then(serde_json::Value::as_str)
                        {
                            history.push(ThinkerMessage::ToolResult {
                                content: output.to_owned(),
                            });
                        }
                    }
                    ClientEvent::ResponseCancel => {
                        for action in duplex.on_client_cancel() {
                            if let DuplexAction::SendEvent(ev) = action {
                                commit_history_on_done(&ev, &mut history, &mut pending_user_audio, &mut pending_tool_calls);
                                if !send_server_event(&mut ws_tx, &ev).await {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    drop(leases);
}

fn commit_history_on_done(
    ev: &ServerEvent,
    history: &mut Vec<ThinkerMessage>,
    pending_user_audio: &mut Option<Vec<f32>>,
    pending_tool_calls: &mut Vec<ParsedToolCall>,
) {
    if let ServerEvent::ResponseDone {
        heard_transcript, ..
    } = ev
    {
        if let Some(audio) = pending_user_audio.take() {
            history.push(ThinkerMessage::UserAudio {
                pcm_16k: audio,
                text_suffix: None,
            });
        }
        let calls = std::mem::take(pending_tool_calls);
        if !heard_transcript.is_empty() || !calls.is_empty() {
            history.push(ThinkerMessage::Assistant {
                content: heard_transcript.clone(),
                reasoning: None,
                tool_calls: calls,
            });
        }
    }
}

fn build_turn_messages(
    instructions: &str,
    history: &[ThinkerMessage],
    new_audio: Option<Vec<f32>>,
) -> Vec<ThinkerMessage> {
    let mut msgs = Vec::with_capacity(history.len() + 2);
    if !instructions.trim().is_empty() {
        msgs.push(ThinkerMessage::System(instructions.to_owned()));
    }
    msgs.extend(history.iter().cloned());
    if let Some(pcm_16k) = new_audio {
        msgs.push(ThinkerMessage::UserAudio {
            pcm_16k,
            text_suffix: None,
        });
    }
    msgs
}

#[allow(clippy::too_many_arguments)]
fn spawn_thinker_and_talker(
    thinker: Arc<FishThinkerModel<tensa::DefaultBackend>>,
    talker: Arc<dyn TalkerStream>,
    generation_id: u64,
    response_id: String,
    voice: Option<String>,
    messages: Vec<ThinkerMessage>,
    tools: Vec<serde_json::Value>,
    cancel: Arc<AtomicBool>,
    talker_tx: mpsc::Sender<TalkerAudioChunk>,
    gen_done_tx: mpsc::Sender<GenerationOutcome>,
) {
    tokio::task::spawn_blocking(move || {
        let mut tool_events = Vec::new();
        let mut tool_calls = Vec::new();
        let Ok(mut cache) = thinker.new_cache(4096) else {
            let _ = gen_done_tx.blocking_send(GenerationOutcome {
                generation_id,
                tool_events,
                tool_calls,
            });
            return;
        };
        let (prompt_ids, audio_clips, starts_in_thinking) = if let Some(tok) = thinker.tokenizer() {
            match render_thinker_prompt(
                tok,
                &messages,
                &tools,
                thinker.config().audio_pad_token_id,
                true,
            ) {
                Ok(rendered) => (
                    rendered.token_ids,
                    rendered.audio_clips_16k,
                    rendered.starts_in_thinking,
                ),
                Err(err) => {
                    warn!(error = %err, "failed to render Thinker prompt");
                    let _ = gen_done_tx.blocking_send(GenerationOutcome {
                        generation_id,
                        tool_events,
                        tool_calls,
                    });
                    return;
                }
            }
        } else {
            let Some(ThinkerMessage::UserAudio { pcm_16k, .. }) = messages.last() else {
                let _ = gen_done_tx.blocking_send(GenerationOutcome {
                    generation_id,
                    tool_events,
                    tool_calls,
                });
                return;
            };
            let n_audio = feat_extract_output_len(frames_available(pcm_16k.len()));
            if n_audio == 0 {
                let _ = gen_done_tx.blocking_send(GenerationOutcome {
                    generation_id,
                    tool_events,
                    tool_calls,
                });
                return;
            }
            (
                vec![thinker.config().audio_pad_token_id; n_audio],
                vec![pcm_16k.clone()],
                false,
            )
        };

        let clip_refs: Vec<&[f32]> = audio_clips.iter().map(Vec::as_slice).collect();
        let mut chunker = SentenceChunker::default();
        let opts = GenerateOptions {
            max_new_tokens: 512,
            stop_token_ids: Vec::new(),
            starts_in_thinking,
        };

        let generated =
            thinker.generate_stream(&mut cache, &prompt_ids, &clip_refs, &opts, &cancel, |ev| {
                match ev {
                    ThinkerStreamEvent::ThinkingDelta(_) => {}
                    ThinkerStreamEvent::SpeakDelta(delta) => {
                        for sentence in chunker.push(&delta) {
                            talker.synthesize_sentence(
                                generation_id,
                                sentence,
                                voice.clone(),
                                Arc::clone(&cancel),
                                talker_tx.clone(),
                            );
                        }
                    }
                    ThinkerStreamEvent::ToolCall(call) => {
                        tool_events.push(ServerEvent::FunctionCallArgumentsDone {
                            response_id: response_id.clone(),
                            call_id: format!("call_{}", Uuid::new_v4().simple()),
                            name: call.name.clone(),
                            arguments: call.arguments.to_string(),
                        });
                        tool_calls.push(call);
                    }
                }
            });
        if let Err(err) = generated {
            warn!(error = %err, %generation_id, "Thinker stream failed during realtime turn");
        }
        if !cancel.load(Ordering::Acquire)
            && let Some(tail) = chunker.flush()
        {
            talker.synthesize_sentence(generation_id, tail, voice, Arc::clone(&cancel), talker_tx);
        }
        let _ = gen_done_tx.blocking_send(GenerationOutcome {
            generation_id,
            tool_events,
            tool_calls,
        });
    });
}

/// Standalone ATD WebSocket message for `WS /v1/atd/session`.
#[derive(Debug, Deserialize)]
struct AtdWsChunkMsg {
    /// Base64 16 kHz signed 16-bit PCM chunk (`5360` samples first chunk, `5120` thereafter).
    pcm16_b64: String,
    /// Whether assistant audio is currently playing.
    #[serde(default)]
    playing: bool,
}

async fn handle_atd_ws(
    socket: WebSocket,
    state: RealtimeRouterState,
    guard: Option<axum::Extension<UpgradeGuard>>,
) {
    let shutdown = guard.as_ref().map(|g| g.signal.clone()).unwrap_or_default();
    if shutdown.is_triggered() {
        return;
    }
    let (mut ws_tx, ws_rx) = socket.split();
    let lease = match state
        .models
        .acquire(&state.atd_model_id, AcquireOptions::default())
        .await
    {
        Ok(l) => l,
        Err(err) => {
            let _ = ws_tx
                .send(Message::Text(
                    serde_json::json!({ "error": err.to_string() })
                        .to_string()
                        .into(),
                ))
                .await;
            return;
        }
    };
    let Some(atd) = lease.downcast_ref::<LoadedFishAtd>() else {
        return;
    };
    let Ok(mut session) = AtdStreamingSession::new(atd.model(), AtdSessionOptions::default())
    else {
        return;
    };

    let mut ws_rx = std::pin::pin!(ws_rx.take_until(shutdown.wait()));
    while let Some(Ok(msg)) = ws_rx.next().await {
        let Message::Text(text) = msg else {
            if matches!(msg, Message::Close(_)) {
                break;
            }
            continue;
        };
        let Ok(req) = serde_json::from_str::<AtdWsChunkMsg>(&text) else {
            continue;
        };
        let Ok(samples) = decode_wire_audio(&req.pcm16_b64, WireAudioFormat::Pcm16_24k) else {
            continue;
        };
        match session.step(&samples, req.playing) {
            Ok(res) => {
                if let Ok(json) = serde_json::to_string(&res)
                    && ws_tx.send(Message::Text(json.into())).await.is_err()
                {
                    break;
                }
            }
            Err(err) => {
                let _ = ws_tx
                    .send(Message::Text(
                        serde_json::json!({ "error": err.to_string() })
                            .to_string()
                            .into(),
                    ))
                    .await;
                break;
            }
        }
    }
    drop(lease);
}
