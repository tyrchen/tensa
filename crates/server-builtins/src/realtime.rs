//! Fish Audio Realtime1-Mini full-duplex voice agent server plugin (`WS /v1/realtime`,
//! `WS /v1/atd/session`, and `POST /v1/realtime/chat`) reusing `VoxCPM2` for low-latency streaming
//! speech output (`clade:RFC-134`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use axum::{
    Json, Router,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use futures_util::{SinkExt as _, StreamExt as _};
use serde::{Deserialize, Serialize};
use tensa_fish_realtime::{
    atd::{AtdSessionOptions, AtdStreamingSession, FishAtdModel},
    audio_encoder::{feat_extract_output_len, frames_available},
    duplex::{
        ClientEvent, DuplexAction, DuplexSession, ErrorBody, SentenceChunker, ServerEvent,
        TalkerAudioChunk, TalkerStream, WireAudioFormat, decimate_48k_to_24k, decode_wire_audio,
        resample_linear,
    },
    thinker::{
        FishThinkerModel, GenerateOptions, ParsedToolCall, ThinkerMessage, ThinkerStreamEvent,
        render_thinker_prompt,
    },
};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    host::UpgradeGuard,
    plugin::{CapabilityPlugin, PluginContext, PluginRegistration},
};
use tensa_voxcpm::core::{StreamEvent, SynthesisRequest};
use tokio::sync::mpsc;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::tts::{LoadedVoxCpm, TtsActorHandle};

/// Default catalog ID for `fishaudio/realtime1-mini-atd`.
pub const DEFAULT_ATD_MODEL_ID: &str = "fish-realtime1-mini-atd";
/// Default catalog ID for `fishaudio/realtime1-mini-thinker`.
pub const DEFAULT_THINKER_MODEL_ID: &str = "fish-realtime1-mini-thinker";
/// Default catalog ID for VoxCPM2 Talker.
pub const DEFAULT_TALKER_MODEL_ID: &str = "voxcpm2";

/// Resident GPU-loaded `FishAtdModel` inside [`ModelManager`].
#[derive(Debug)]
pub struct LoadedFishAtd {
    model: Arc<FishAtdModel<tensa::DefaultBackend>>,
    capabilities: Vec<ModelCapability>,
}

impl LoadedFishAtd {
    /// Returns a cloned handle to the underlying GPU-resident ATD model.
    #[must_use]
    pub fn model(&self) -> Arc<FishAtdModel<tensa::DefaultBackend>> {
        Arc::clone(&self.model)
    }
}

impl LoadedModel for LoadedFishAtd {
    fn memory_bytes(&self) -> u64 {
        self.model.memory_bytes() as u64
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        std::collections::BTreeMap::from([("role".to_owned(), "turn-detector".to_owned())])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for `fishaudio/realtime1-mini-atd`.
#[derive(Debug)]
pub struct FishAtdLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl FishAtdLoader {
    /// Creates a new ATD loader pointing at `model_dir`.
    #[must_use]
    pub fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for FishAtdLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model =
            FishAtdModel::load(Arc::clone(&self.backend), &self.model_dir).map_err(|e| {
                RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: e.to_string(),
                }
            })?;
        Ok(Box::new(LoadedFishAtd {
            model: Arc::new(model),
            capabilities: desc.capabilities.clone(),
        }))
    }
}

/// Resident GPU-loaded `FishThinkerModel` inside [`ModelManager`].
#[derive(Debug)]
pub struct LoadedFishThinker {
    model: Arc<FishThinkerModel<tensa::DefaultBackend>>,
    capabilities: Vec<ModelCapability>,
}

impl LoadedFishThinker {
    /// Returns a cloned handle to the underlying GPU-resident Thinker model.
    #[must_use]
    pub fn model(&self) -> Arc<FishThinkerModel<tensa::DefaultBackend>> {
        Arc::clone(&self.model)
    }
}

impl LoadedModel for LoadedFishThinker {
    fn memory_bytes(&self) -> u64 {
        self.model.memory_bytes() as u64
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        std::collections::BTreeMap::from([("role".to_owned(), "thinker".to_owned())])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for `fishaudio/realtime1-mini-thinker`.
#[derive(Debug)]
pub struct FishThinkerLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl FishThinkerLoader {
    /// Creates a new Thinker loader pointing at `model_dir`.
    #[must_use]
    pub fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for FishThinkerLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model =
            FishThinkerModel::load(Arc::clone(&self.backend), &self.model_dir).map_err(|e| {
                RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: e.to_string(),
                }
            })?;
        Ok(Box::new(LoadedFishThinker {
            model: Arc::new(model),
            capabilities: desc.capabilities.clone(),
        }))
    }
}

/// [`TalkerStream`] adapter driving `tensa`'s resident `VoxCPM2` streaming GPU actor
/// (`48 kHz -> 24 kHz` FIR decimation + cooperative barge-in cancellation).
#[derive(Debug, Clone)]
pub struct VoxCpmTalker {
    handle: TtsActorHandle,
}

impl VoxCpmTalker {
    /// Wraps an active [`TtsActorHandle`] from [`LoadedVoxCpm`].
    #[must_use]
    pub const fn new(handle: TtsActorHandle) -> Self {
        Self { handle }
    }
}

impl TalkerStream for VoxCpmTalker {
    fn synthesize_sentence(
        &self,
        generation_id: u64,
        sentence: String,
        _voice: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<TalkerAudioChunk>,
    ) {
        let handle = self.handle.clone();
        tokio::spawn(async move {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            let req = SynthesisRequest::builder().text(sentence.clone()).build();
            let Ok(mut stream_rx) = handle.synthesize_stream(req).await else {
                return;
            };
            let mut first = true;
            while let Some(ev) = stream_rx.recv().await {
                if cancel.load(Ordering::Acquire) {
                    drop(stream_rx);
                    return;
                }
                match ev {
                    StreamEvent::Chunk(chunk) => {
                        let pcm_24k = if chunk.sample_rate == 48_000 {
                            decimate_48k_to_24k(&chunk.samples)
                        } else {
                            resample_linear(&chunk.samples, chunk.sample_rate as usize, 24_000)
                        };
                        let msg = TalkerAudioChunk {
                            generation_id,
                            sentence_text: if first { Some(sentence.clone()) } else { None },
                            pcm_24k,
                            is_sentence_end: false,
                        };
                        first = false;
                        if tx.send(msg).await.is_err() {
                            return;
                        }
                    }
                    StreamEvent::Done(_) => {
                        let _ = tx
                            .send(TalkerAudioChunk {
                                generation_id,
                                sentence_text: if first { Some(sentence.clone()) } else { None },
                                pcm_24k: Vec::new(),
                                is_sentence_end: true,
                            })
                            .await;
                        return;
                    }
                    StreamEvent::Error(err) => {
                        warn!(error = %err, "VoxCPM2 streaming synthesis failed during realtime turn");
                        return;
                    }
                }
            }
        });
    }
}

/// [`TalkerStream`] adapter driving `tensa`'s resident Fun-CosyVoice 3.0 GPU actor at its native
/// `24 kHz` sample rate (zero `48 kHz -> 24 kHz` decimation, cooperative barge-in cancellation;
/// `clade:DES-526` §7.2).
#[cfg(feature = "cosyvoice3")]
#[derive(Debug, Clone)]
pub struct CosyVoice3Talker {
    handle: crate::cosyvoice3::CosyVoice3ActorHandle,
}

#[cfg(feature = "cosyvoice3")]
impl CosyVoice3Talker {
    /// Wraps an active [`crate::cosyvoice3::CosyVoice3ActorHandle`] from
    /// [`crate::cosyvoice3::LoadedCosyVoice3`].
    #[must_use]
    pub const fn new(handle: crate::cosyvoice3::CosyVoice3ActorHandle) -> Self {
        Self { handle }
    }
}

#[cfg(feature = "cosyvoice3")]
impl TalkerStream for CosyVoice3Talker {
    fn synthesize_sentence(
        &self,
        generation_id: u64,
        sentence: String,
        voice: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<TalkerAudioChunk>,
    ) {
        let handle = self.handle.clone();
        tokio::spawn(async move {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            let requested_voice = voice
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let (voice_id, ref_audio_bytes, prompt_text) = if let Some(vid) = requested_voice {
                match crate::cosyvoice3::load_voice_store_fallback(&vid).await {
                    Some((wav, pt)) => (Some(vid), Some(wav), pt),
                    None => (Some(vid), None, None),
                }
            } else if let Some((vid, wav, pt)) =
                crate::cosyvoice3::load_default_voice_fallback().await
            {
                (Some(vid), wav, pt)
            } else {
                warn!(
                    "CosyVoice3 realtime talker has no voice selected and no saved default voice \
                     (save a voice via POST /v1/audio/voices or set \
                     TENSA_COSYVOICE3_DEFAULT_VOICE)"
                );
                let _ = tx
                    .send(TalkerAudioChunk {
                        generation_id,
                        sentence_text: Some(sentence),
                        pcm_24k: Vec::new(),
                        is_sentence_end: true,
                    })
                    .await;
                return;
            };
            let req = tensa_cosyvoice3::SynthesisRequest {
                text: sentence.clone(),
                voice_id,
                ref_audio_bytes,
                prompt_text,
                instruct: None,
                sampling: None,
                seed: 1986,
            };
            let Ok(mut stream_rx) = handle.synthesize_stream(req, Arc::clone(&cancel)).await else {
                return;
            };
            let mut first = true;
            while let Some(ev) = stream_rx.recv().await {
                if cancel.load(Ordering::Acquire) {
                    drop(stream_rx);
                    return;
                }
                match ev {
                    tensa_cosyvoice3::StreamEvent::Chunk(chunk) => {
                        let pcm_24k = if chunk.sample_rate == 24_000 {
                            chunk.samples
                        } else {
                            resample_linear(&chunk.samples, chunk.sample_rate as usize, 24_000)
                        };
                        let msg = TalkerAudioChunk {
                            generation_id,
                            sentence_text: if first { Some(sentence.clone()) } else { None },
                            pcm_24k,
                            is_sentence_end: false,
                        };
                        first = false;
                        if tx.send(msg).await.is_err() {
                            return;
                        }
                    }
                    tensa_cosyvoice3::StreamEvent::Done(_) => {
                        let _ = tx
                            .send(TalkerAudioChunk {
                                generation_id,
                                sentence_text: if first { Some(sentence.clone()) } else { None },
                                pcm_24k: Vec::new(),
                                is_sentence_end: true,
                            })
                            .await;
                        return;
                    }
                    tensa_cosyvoice3::StreamEvent::Error(err) => {
                        warn!(
                            error = %err,
                            "CosyVoice3 streaming synthesis failed during realtime turn"
                        );
                        return;
                    }
                    _ => {}
                }
            }
        });
    }
}

/// Shared state mounted on `/v1/realtime`, `/v1/atd/session`, and `/v1/realtime/chat`.
#[derive(Debug, Clone)]
pub struct RealtimeRouterState {
    pub(crate) models: ModelManager,
    pub(crate) atd_model_id: String,
    pub(crate) thinker_model_id: String,
    pub(crate) tts_model_id: String,
}

/// Builds the `/v1` sub-router exposing `WS /v1/realtime`, `WS /v1/atd/session`, and
/// `POST /v1/realtime/chat`.
pub fn realtime_v1_router(state: RealtimeRouterState) -> Router {
    Router::new()
        .route("/realtime", get(ws_realtime_upgrade))
        .route("/atd/session", get(ws_atd_upgrade))
        .route("/realtime/chat", post(post_realtime_audio_chat))
        .with_state(state)
}

async fn ws_realtime_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<RealtimeRouterState>,
    guard: Option<axum::Extension<UpgradeGuard>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_realtime_ws(socket, state, guard))
}

async fn ws_atd_upgrade(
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

// ---------------------------------------------------------------------------
// POST /v1/realtime/chat — OpenAI-style multimodal `input_audio` HTTP endpoint
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct AudioChatRequest {
    messages: Vec<AudioChatMessage>,
    #[serde(default)]
    tools: Vec<serde_json::Value>,
    #[serde(default = "default_enable_thinking")]
    enable_thinking: bool,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct AudioChatMessage {
    role: String,
    content: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct AudioChatResponse {
    model: String,
    content: String,
    reasoning_content: String,
    tool_calls: Vec<ParsedToolCall>,
    generated_tokens: usize,
}

const fn default_enable_thinking() -> bool {
    true
}

const fn default_max_tokens() -> usize {
    512
}

async fn post_realtime_audio_chat(
    State(state): State<RealtimeRouterState>,
    Json(req): Json<AudioChatRequest>,
) -> Response {
    let lease = match state
        .models
        .acquire(&state.thinker_model_id, AcquireOptions::default())
        .await
    {
        Ok(l) => l,
        Err(err) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response();
        }
    };
    let Some(thinker_loaded) = lease.downcast_ref::<LoadedFishThinker>() else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "registered thinker model has unexpected type" })),
        )
            .into_response();
    };
    let thinker = thinker_loaded.model();
    let model_id = state.thinker_model_id.clone();

    let mut messages = Vec::with_capacity(req.messages.len());
    for msg in &req.messages {
        match parse_audio_chat_message(msg) {
            Ok(m) => messages.push(m),
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": err })),
                )
                    .into_response();
            }
        }
    }

    let max_tokens = req.max_tokens.clamp(1, 2048);
    let enable_thinking = req.enable_thinking;
    let tools = req.tools;

    let res = tokio::task::spawn_blocking(move || -> Result<AudioChatResponse, String> {
        let tok = thinker
            .tokenizer()
            .ok_or_else(|| "Thinker checkpoint is missing tokenizer.json".to_owned())?;
        let rendered = render_thinker_prompt(
            tok,
            &messages,
            &tools,
            thinker.config().audio_pad_token_id,
            enable_thinking,
        )
        .map_err(|e| e.to_string())?;
        let mut cache = thinker.new_cache(4096).map_err(|e| e.to_string())?;
        let clips: Vec<&[f32]> = rendered.audio_clips_16k.iter().map(Vec::as_slice).collect();
        let cancel = AtomicBool::new(false);
        let opts = GenerateOptions {
            max_new_tokens: max_tokens,
            stop_token_ids: Vec::new(),
            starts_in_thinking: rendered.starts_in_thinking,
        };
        let mut content = String::new();
        let mut reasoning_content = String::new();
        let mut tool_calls = Vec::new();
        let generated = thinker
            .generate_stream(
                &mut cache,
                &rendered.token_ids,
                &clips,
                &opts,
                &cancel,
                |ev| match ev {
                    ThinkerStreamEvent::ThinkingDelta(s) => reasoning_content.push_str(&s),
                    ThinkerStreamEvent::SpeakDelta(s) => content.push_str(&s),
                    ThinkerStreamEvent::ToolCall(c) => tool_calls.push(c),
                },
            )
            .map_err(|e| e.to_string())?;
        Ok(AudioChatResponse {
            model: model_id,
            content: content.trim().to_owned(),
            reasoning_content: reasoning_content.trim().to_owned(),
            tool_calls,
            generated_tokens: generated.len(),
        })
    })
    .await;
    drop(lease);

    match res {
        Ok(Ok(body)) => (StatusCode::OK, Json(body)).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

fn parse_audio_chat_message(msg: &AudioChatMessage) -> Result<ThinkerMessage, String> {
    match msg.role.as_str() {
        "system" => Ok(ThinkerMessage::System(
            msg.content.as_str().unwrap_or_default().to_owned(),
        )),
        "assistant" => Ok(ThinkerMessage::Assistant {
            content: msg.content.as_str().unwrap_or_default().to_owned(),
            reasoning: None,
            tool_calls: Vec::new(),
        }),
        "tool" => Ok(ThinkerMessage::ToolResult {
            content: msg.content.as_str().unwrap_or_default().to_owned(),
        }),
        "user" => {
            if let Some(s) = msg.content.as_str() {
                return Ok(ThinkerMessage::UserText(s.to_owned()));
            }
            let Some(parts) = msg.content.as_array() else {
                return Err("user content must be string or array of content parts".to_owned());
            };
            let mut audio_16k: Option<Vec<f32>> = None;
            let mut text_parts = Vec::new();
            for part in parts {
                let kind = part.get("type").and_then(serde_json::Value::as_str);
                match kind {
                    Some("text") => {
                        if let Some(t) = part.get("text").and_then(serde_json::Value::as_str) {
                            text_parts.push(t.to_owned());
                        }
                    }
                    Some("input_audio") => {
                        let ia = part
                            .get("input_audio")
                            .ok_or_else(|| "missing input_audio object".to_owned())?;
                        let data_b64 = ia
                            .get("data")
                            .and_then(serde_json::Value::as_str)
                            .ok_or_else(|| "missing input_audio.data".to_owned())?;
                        let fmt = ia
                            .get("format")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("wav");
                        let pcm = decode_input_audio_16k(data_b64, fmt)?;
                        audio_16k = Some(pcm);
                    }
                    _ => {}
                }
            }
            let suffix = if text_parts.is_empty() {
                None
            } else {
                Some(text_parts.join("\n"))
            };
            if let Some(pcm_16k) = audio_16k {
                Ok(ThinkerMessage::UserAudio {
                    pcm_16k,
                    text_suffix: suffix,
                })
            } else {
                Ok(ThinkerMessage::UserText(suffix.unwrap_or_default()))
            }
        }
        other => Err(format!("unsupported message role `{other}`")),
    }
}

fn decode_input_audio_16k(b64: &str, format: &str) -> Result<Vec<f32>, String> {
    let bytes = BASE64
        .decode(b64)
        .map_err(|e| format!("invalid base64 audio: {e}"))?;
    if format.eq_ignore_ascii_case("pcm16") {
        let samples = decode_wire_audio(b64, WireAudioFormat::Pcm16_24k)?;
        return Ok(samples);
    }
    // Minimal RIFF/WAV PCM16 / Float32 decoder (handles mono/stereo at any sample rate -> 16 kHz).
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("expected RIFF/WAVE or pcm16 audio payload".to_owned());
    }
    let mut pos = 12_usize;
    let mut audio_format = 1_u16;
    let mut channels = 1_u16;
    let mut sample_rate = 16_000_u32;
    let mut bits_per_sample = 16_u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        if id == b"fmt " && body_end - body_start >= 16 {
            let b = &bytes[body_start..body_end];
            audio_format = u16::from_le_bytes([b[0], b[1]]);
            channels = u16::from_le_bytes([b[2], b[3]]).max(1);
            sample_rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]).max(1);
            bits_per_sample = u16::from_le_bytes([b[14], b[15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
            break;
        }
        pos = body_end + (size & 1);
    }

    let raw = data_slice.ok_or_else(|| "WAV missing data chunk".to_owned())?;
    let ch = usize::from(channels);
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let samples: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from(i16::from_le_bytes(c)) / 32_768.0)
                .collect();
            samples
                .chunks_exact(ch)
                .map(|frame| frame.iter().sum::<f32>() / (ch as f32))
                .collect()
        }
        (3, 32) => {
            let samples: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            samples
                .chunks_exact(ch)
                .map(|frame| frame.iter().sum::<f32>() / (ch as f32))
                .collect()
        }
        _ => {
            return Err(format!(
                "unsupported WAV encoding format={audio_format} bits={bits_per_sample}"
            ));
        }
    };
    Ok(resample_linear(&mono, sample_rate as usize, 16_000))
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

/// Resolves the latest cached HuggingFace snapshot directory under `~/.cache/huggingface/hub`
/// for any of the candidate `org/repo` IDs (synchronous startup plugin discovery).
#[allow(clippy::disallowed_methods)]
fn find_hf_cached_snapshot(candidates: &[&str]) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    for repo_id in candidates {
        let folder = format!("models--{}", repo_id.replace('/', "--"));
        let snapshots = hub.join(&folder).join("snapshots");
        let Ok(entries) = std::fs::read_dir(&snapshots) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.join("config.json").is_file() {
                return Some(path);
            }
        }
    }
    None
}

/// Open-Closed [`CapabilityPlugin`] registering Fish Audio Realtime1-Mini (`ATD` + `Thinker`)
/// and mounting `WS /v1/realtime`, `WS /v1/atd/session`, and `POST /v1/realtime/chat`.
#[derive(Debug)]
pub struct FishRealtimePlugin {
    backend: Arc<tensa::DefaultBackend>,
    atd_model_dir: Option<PathBuf>,
    thinker_model_dir: Option<PathBuf>,
    atd_model_id: String,
    thinker_model_id: String,
    tts_model_id: String,
}

impl FishRealtimePlugin {
    /// Creates a new [`FishRealtimePlugin`].
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        atd_model_dir: Option<PathBuf>,
        thinker_model_dir: Option<PathBuf>,
        tts_model_id: String,
    ) -> Self {
        Self {
            backend,
            atd_model_dir,
            thinker_model_dir,
            atd_model_id: DEFAULT_ATD_MODEL_ID.to_owned(),
            thinker_model_id: DEFAULT_THINKER_MODEL_ID.to_owned(),
            tts_model_id,
        }
    }
}

impl CapabilityPlugin for FishRealtimePlugin {
    fn name(&self) -> &'static str {
        "fish-realtime"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let atd_dir = self
            .atd_model_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_FISH_ATD_DIR").map(PathBuf::from))
            .or_else(|| find_hf_cached_snapshot(&["fishaudio/realtime1-mini-atd"]));
        let thinker_dir = self
            .thinker_model_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_FISH_THINKER_DIR").map(PathBuf::from))
            .or_else(|| {
                find_hf_cached_snapshot(&[
                    "pratikgx/realtime1-mini-thinker-mlx-4bit",
                    "fishaudio/realtime1-mini-thinker",
                ])
            });

        let mut reg = PluginRegistration::default();
        if let Some(dir) = atd_dir.filter(|dir| dir.join("config.json").is_file()) {
            let desc = ModelDescriptor {
                id: self.atd_model_id.clone(),
                family: "fish-atd".into(),
                capabilities: vec![ModelCapability::TurnDetection],
                estimated_bytes: 10 << 30,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            };
            let loader = FishAtdLoader::new(self.backend.clone(), dir);
            ctx.models
                .try_register_model(desc, Arc::new(loader))
                .map_err(|err| err.to_string())?;
            reg.registered_models.push(self.atd_model_id.clone());
            reg.advertised_capabilities
                .push(ModelCapability::TurnDetection.as_str().to_owned());
        }
        if let Some(dir) = thinker_dir.filter(|dir| dir.join("config.json").is_file()) {
            let desc = ModelDescriptor {
                id: self.thinker_model_id.clone(),
                family: "fish-thinker".into(),
                capabilities: vec![ModelCapability::Chat, ModelCapability::Realtime],
                estimated_bytes: 21 << 30,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            };
            let loader = FishThinkerLoader::new(self.backend.clone(), dir);
            ctx.models
                .try_register_model(desc, Arc::new(loader))
                .map_err(|err| err.to_string())?;
            reg.registered_models.push(self.thinker_model_id.clone());
            reg.advertised_capabilities
                .push(ModelCapability::Realtime.as_str().to_owned());
        }
        if reg.registered_models.is_empty() {
            return Ok(None);
        }

        let router_state = RealtimeRouterState {
            models: ctx.models.clone(),
            atd_model_id: self.atd_model_id.clone(),
            thinker_model_id: self.thinker_model_id.clone(),
            tts_model_id: self.tts_model_id.clone(),
        };
        reg.v1_router = Some(realtime_v1_router(router_state));
        Ok(Some(reg))
    }
}
