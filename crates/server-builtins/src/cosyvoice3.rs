//! On-demand Fun-CosyVoice 3.0 TTS loader, dedicated GPU OS Actor, `/v1/audio/speech` handler,
//! and native 24 kHz streaming support for unified `WS /v1/realtime` (`clade:DES-526`,
//! `clade:PLAN-120` Phase 5).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use tensa_core::Backend;
use tensa_cosyvoice3::{
    BiStreamSession, CosyVoice3Engine, CosyVoice3Error, StreamEvent, SynthesisRequest,
    SynthesisStats, audio::encode_wav_pcm16_bytes,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tensa_voxcpm::core::{
    VoiceAudioKind, VoiceName, VoiceStore,
    audio::{
        MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED, StreamingTimePitch,
        apply_edge_fade,
    },
};
use tokio::sync::{mpsc, oneshot};

/// Slow-consumer backpressure ceiling before aborting a stalled stream (`clade:DES-526` §8 #6).
const STREAM_BACKPRESSURE_TIMEOUT: Duration = Duration::from_secs(10);

/// Default persistent directory for `.cv3_voice` speaker profiles.
#[must_use]
pub fn default_voices_dir() -> PathBuf {
    VoiceStore::default_dir().join("cosyvoice3")
}

/// Resolves a saved voice's reference WAV bytes + optional transcript from the shared
/// [`VoiceStore`] when not yet cached in `.cv3_voice`.
pub async fn load_voice_store_fallback(voice_id: &str) -> Option<(Vec<u8>, Option<String>)> {
    let vname = VoiceName::parse(voice_id).ok()?;
    tokio::task::spawn_blocking(move || {
        let store = VoiceStore::open(VoiceStore::default_dir()).ok()?;
        let audio = store
            .read_audio_bytes(&vname, VoiceAudioKind::Reference)
            .or_else(|_| store.read_audio_bytes(&vname, VoiceAudioKind::Prompt))
            .ok()?;
        let prompt_text = store.get(&vname).ok().and_then(|m| m.prompt_text);
        Some((audio, prompt_text))
    })
    .await
    .ok()
    .flatten()
}

/// Resolves a default saved voice for sessions (such as `WS /v1/realtime`) that omit an explicit
/// `voice` parameter.
///
/// Resolution order:
/// 1. `TENSA_COSYVOICE3_DEFAULT_VOICE` environment variable (from [`VoiceStore`] or `.cv3_voice`).
/// 2. Saved `"default"` voice in [`VoiceStore`], otherwise the first saved voice alphabetically.
/// 3. Pre-encoded `"default.cv3_voice"` or first `.cv3_voice` file in [`default_voices_dir`].
pub async fn load_default_voice_fallback() -> Option<(String, Option<Vec<u8>>, Option<String>)> {
    let env_voice = std::env::var("TENSA_COSYVOICE3_DEFAULT_VOICE")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty());
    tokio::task::spawn_blocking(move || {
        let cv3_dir = default_voices_dir();
        let store = VoiceStore::open(VoiceStore::default_dir()).ok();

        let try_voice_id = |vid: &str| -> Option<(String, Option<Vec<u8>>, Option<String>)> {
            if let Some(ref s) = store
                && let Ok(vname) = VoiceName::parse(vid)
                && let Ok(audio) = s
                    .read_audio_bytes(&vname, VoiceAudioKind::Reference)
                    .or_else(|_| s.read_audio_bytes(&vname, VoiceAudioKind::Prompt))
            {
                let prompt_text = s.get(&vname).ok().and_then(|m| m.prompt_text);
                return Some((vid.to_owned(), Some(audio), prompt_text));
            }
            if cv3_dir.join(format!("{vid}.cv3_voice")).is_file() {
                return Some((vid.to_owned(), None, None));
            }
            None
        };

        if let Some(ref preferred) = env_voice
            && let Some(found) = try_voice_id(preferred)
        {
            return Some(found);
        }
        if let Some(found) = try_voice_id("default") {
            return Some(found);
        }
        if let Some(ref s) = store
            && let Ok(mut list) = s.list()
        {
            list.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
            for item in list {
                if let Some(found) = try_voice_id(item.name.as_str()) {
                    return Some(found);
                }
            }
        }
        #[allow(clippy::disallowed_methods)] // executed inside tokio::task::spawn_blocking
        if let Ok(entries) = std::fs::read_dir(&cv3_dir) {
            let mut stems: Vec<String> = entries
                .filter_map(Result::ok)
                .filter_map(|e| {
                    let p = e.path();
                    if p.extension().and_then(|ext| ext.to_str()) == Some("cv3_voice") {
                        p.file_stem().and_then(|s| s.to_str()).map(str::to_owned)
                    } else {
                        None
                    }
                })
                .collect();
            stems.sort();
            if let Some(first) = stems.into_iter().next() {
                return Some((first, None, None));
            }
        }
        None
    })
    .await
    .ok()
    .flatten()
}

/// Typed HTTP error separating client validation failures (`400`) from worker/runtime failures
/// (`500`).
#[derive(Debug, Clone)]
pub enum CosyVoice3HttpError {
    /// Invalid request parameter or unsupported format (`400 Bad Request`).
    BadRequest(String),
    /// Internal synthesis or actor worker error (`500 Internal Server Error`).
    Internal(String),
}

enum CosyCommand {
    Synthesize {
        request: Box<SynthesisRequest>,
        cancel: Arc<AtomicBool>,
        reply: oneshot::Sender<Result<(Vec<f32>, SynthesisStats), CosyVoice3HttpError>>,
    },
    SynthesizeStream {
        request: Box<SynthesisRequest>,
        cancel: Arc<AtomicBool>,
        stream_tx: mpsc::Sender<StreamEvent>,
    },
    DeleteVoice {
        voice_id: String,
        reply: oneshot::Sender<Result<bool, String>>,
    },
    Shutdown,
}

/// Cloneable async handle to the dedicated `cosyvoice3-gpu` OS worker thread.
#[derive(Debug, Clone)]
pub struct CosyVoice3ActorHandle {
    tx: mpsc::Sender<CosyCommand>,
    sample_rate: u32,
    model_id: String,
}

impl CosyVoice3ActorHandle {
    /// Native output PCM sample rate (`24_000` Hz).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Model identifier reported by this worker.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Runs full offline synthesis on the dedicated GPU actor thread.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3HttpError`] if the worker stopped, validation fails, or synthesis fails.
    pub async fn synthesize(
        &self,
        request: SynthesisRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<(Vec<f32>, SynthesisStats), CosyVoice3HttpError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(CosyCommand::Synthesize {
                request: Box::new(request),
                cancel,
                reply: reply_tx,
            })
            .await
            .map_err(|_| {
                CosyVoice3HttpError::Internal("CosyVoice3 GPU worker stopped".to_owned())
            })?;
        reply_rx.await.map_err(|_| {
            CosyVoice3HttpError::Internal("CosyVoice3 GPU worker dropped reply".to_owned())
        })?
    }

    /// Symmetrically deletes a cached `.cv3_voice` profile from the actor's memory and disk cache.
    ///
    /// # Errors
    ///
    /// Returns an error string if the worker stopped or deletion fails.
    pub async fn delete_voice(&self, voice_id: String) -> Result<bool, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(CosyCommand::DeleteVoice {
                voice_id,
                reply: reply_tx,
            })
            .await
            .map_err(|_| "CosyVoice3 GPU worker stopped".to_owned())?;
        reply_rx
            .await
            .map_err(|_| "CosyVoice3 GPU worker dropped reply".to_owned())?
    }

    /// Starts native 24 kHz chunked streaming synthesis on the dedicated GPU actor thread.
    ///
    /// # Errors
    ///
    /// Returns an error string if the worker channel is closed.
    pub async fn synthesize_stream(
        &self,
        request: SynthesisRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<mpsc::Receiver<StreamEvent>, String> {
        let (stream_tx, stream_rx) = mpsc::channel(16);
        self.tx
            .send(CosyCommand::SynthesizeStream {
                request: Box::new(request),
                cancel,
                stream_tx,
            })
            .await
            .map_err(|_| "CosyVoice3 GPU worker stopped".to_owned())?;
        Ok(stream_rx)
    }
}

/// Resident Fun-CosyVoice 3.0 synthesis engine managed by [`tensa_runtime::ModelManager`].
///
/// Dropping this handle sets the shutdown flag, joins the `cosyvoice3-gpu` OS thread, and reclaims
/// all GPU residency inside `backend.with_autoreleasepool`.
#[derive(Debug)]
pub struct LoadedCosyVoice3 {
    handle: CosyVoice3ActorHandle,
    shutdown: Arc<AtomicBool>,
    active_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    join: Option<JoinHandle<()>>,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedCosyVoice3 {
    /// Spawns a dedicated `cosyvoice3-gpu` OS thread loading `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::LoadFailed`] on weight load or thread spawn failure.
    pub fn spawn_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        voices_dir: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let (tx, mut rx) = mpsc::channel::<CosyCommand>(16);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(u64, u32), String>>(1);
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let active_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));
        let active_cancel_bg = Arc::clone(&active_cancel);

        let join = thread::Builder::new()
            .name("cosyvoice3-gpu".to_owned())
            .spawn(move || {
                #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
                let engine_res = CosyVoice3Engine::from_pretrained_metal(
                    Arc::clone(&backend),
                    &model_dir,
                    voices_dir,
                );
                #[cfg(feature = "cuda")]
                let engine_res = CosyVoice3Engine::from_pretrained_cuda(
                    Arc::clone(&backend),
                    &model_dir,
                    voices_dir,
                );
                #[cfg(not(any(target_os = "macos", target_os = "ios", feature = "cuda")))]
                let engine_res = CosyVoice3Engine::from_pretrained(&model_dir, voices_dir);

                let mut engine = match engine_res {
                    Ok(e) => {
                        let mem = e.residency_bytes().max(estimated_floor_bytes);
                        let sr = e.sample_rate();
                        tracing::info!(
                            backend = e.backend_name(),
                            residency_mib = mem / (1024 * 1024),
                            "cosyvoice3-gpu actor loaded checkpoint onto GPU"
                        );
                        if ready_tx.send(Ok((mem, sr))).is_err() {
                            backend.with_autoreleasepool(|| drop(e));
                            return;
                        }
                        e
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err.to_string()));
                        return;
                    }
                };

                while !shutdown_bg.load(Ordering::Acquire) {
                    let Some(cmd) = rx.blocking_recv() else {
                        break;
                    };
                    match cmd {
                        CosyCommand::Shutdown => break,
                        CosyCommand::Synthesize {
                            request,
                            cancel,
                            reply,
                        } => {
                            if let Ok(mut slot) = active_cancel_bg.lock() {
                                *slot = Some(Arc::clone(&cancel));
                            }
                            if shutdown_bg.load(Ordering::Acquire) {
                                cancel.store(true, Ordering::Release);
                            }
                            let res = engine.synthesize(&request, &cancel).map_err(|e| match e {
                                CosyVoice3Error::Validation { .. } | CosyVoice3Error::Audio(_) => {
                                    CosyVoice3HttpError::BadRequest(e.to_string())
                                }
                                other => CosyVoice3HttpError::Internal(other.to_string()),
                            });
                            if let Ok(mut slot) = active_cancel_bg.lock() {
                                *slot = None;
                            }
                            let _ = reply.send(res);
                        }
                        CosyCommand::SynthesizeStream {
                            request,
                            cancel,
                            stream_tx,
                        } => {
                            if let Ok(mut slot) = active_cancel_bg.lock() {
                                *slot = Some(Arc::clone(&cancel));
                            }
                            if shutdown_bg.load(Ordering::Acquire) {
                                cancel.store(true, Ordering::Release);
                            }
                            run_streaming_command(
                                &mut engine,
                                &request,
                                &cancel,
                                &shutdown_bg,
                                &stream_tx,
                            );
                            if let Ok(mut slot) = active_cancel_bg.lock() {
                                *slot = None;
                            }
                        }
                        CosyCommand::DeleteVoice { voice_id, reply } => {
                            let res = engine
                                .delete_voice_profile(&voice_id)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                    }
                }

                backend.with_autoreleasepool(|| {
                    drop(engine);
                });
                tracing::info!(
                    allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                    "cosyvoice3-gpu actor shut down cleanly and reclaimed GPU memory"
                );
            })
            .map_err(|err| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to spawn cosyvoice3-gpu thread: {err}"),
            })?;

        let (memory_bytes, sample_rate) = ready_rx
            .recv()
            .map_err(|_| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: "cosyvoice3-gpu thread exited before readiness".to_owned(),
            })?
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;

        Ok(Self {
            handle: CosyVoice3ActorHandle {
                tx,
                sample_rate,
                model_id,
            },
            shutdown,
            active_cancel,
            join: Some(join),
            memory_bytes,
            capabilities: vec![ModelCapability::Tts],
        })
    }

    /// Clones the async [`CosyVoice3ActorHandle`].
    #[must_use]
    pub fn handle(&self) -> CosyVoice3ActorHandle {
        self.handle.clone()
    }
}

fn send_stream_event_bounded(
    stream_tx: &mpsc::Sender<StreamEvent>,
    mut event: StreamEvent,
    cancel: &AtomicBool,
    shutdown: &AtomicBool,
) -> bool {
    let deadline = Instant::now() + STREAM_BACKPRESSURE_TIMEOUT;
    loop {
        if shutdown.load(Ordering::Acquire) || cancel.load(Ordering::Acquire) {
            return false;
        }
        match stream_tx.try_send(event) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Closed(_)) => return false,
            Err(mpsc::error::TrySendError::Full(returned)) => {
                if Instant::now() >= deadline {
                    tracing::warn!("cosyvoice3-gpu stream consumer exceeded 10 s backpressure cap");
                    return false;
                }
                event = returned;
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

fn run_streaming_command(
    engine: &mut CosyVoice3Engine,
    request: &SynthesisRequest,
    cancel: &AtomicBool,
    shutdown: &AtomicBool,
    stream_tx: &mpsc::Sender<StreamEvent>,
) {
    let profile = match engine.resolve_voice_profile(request) {
        Ok(p) => p,
        Err(err) => {
            let _ = send_stream_event_bounded(
                stream_tx,
                StreamEvent::Error(err.to_string()),
                cancel,
                shutdown,
            );
            return;
        }
    };
    let mut sess = match BiStreamSession::open(
        engine,
        profile,
        request.prompt_text.as_deref(),
        request.instruct.as_deref(),
        request.sampling.clone(),
        request.seed,
    ) {
        Ok(s) => s,
        Err(err) => {
            let _ = send_stream_event_bounded(
                stream_tx,
                StreamEvent::Error(err.to_string()),
                cancel,
                shutdown,
            );
            return;
        }
    };

    if shutdown.load(Ordering::Acquire) || cancel.load(Ordering::Acquire) {
        sess.abort(tensa_cosyvoice3::CloseReason::Cancelled);
        return;
    }

    let mut consumer_alive = true;
    let push_res = sess.push_text_with(engine, &request.text, cancel, |chunk| {
        if send_stream_event_bounded(stream_tx, StreamEvent::Chunk(chunk), cancel, shutdown) {
            std::ops::ControlFlow::Continue(())
        } else {
            consumer_alive = false;
            let reason = if shutdown.load(Ordering::Acquire) || cancel.load(Ordering::Acquire) {
                tensa_cosyvoice3::CloseReason::Cancelled
            } else {
                tensa_cosyvoice3::CloseReason::SlowConsumer
            };
            std::ops::ControlFlow::Break(reason)
        }
    });
    if let Err(err) = push_res {
        let _ = send_stream_event_bounded(
            stream_tx,
            StreamEvent::Error(err.to_string()),
            cancel,
            shutdown,
        );
        return;
    }
    if !consumer_alive {
        return;
    }

    if let Err(err) = sess.begin_drain() {
        let _ = send_stream_event_bounded(
            stream_tx,
            StreamEvent::Error(err.to_string()),
            cancel,
            shutdown,
        );
        return;
    }
    let finish_res = sess.finish_with(engine, cancel, |chunk| {
        if send_stream_event_bounded(stream_tx, StreamEvent::Chunk(chunk), cancel, shutdown) {
            std::ops::ControlFlow::Continue(())
        } else {
            consumer_alive = false;
            let reason = if shutdown.load(Ordering::Acquire) || cancel.load(Ordering::Acquire) {
                tensa_cosyvoice3::CloseReason::Cancelled
            } else {
                tensa_cosyvoice3::CloseReason::SlowConsumer
            };
            std::ops::ControlFlow::Break(reason)
        }
    });
    match finish_res {
        Ok(stats) => {
            if consumer_alive {
                let _ = send_stream_event_bounded(
                    stream_tx,
                    StreamEvent::Done(stats),
                    cancel,
                    shutdown,
                );
            }
        }
        Err(err) => {
            let _ = send_stream_event_bounded(
                stream_tx,
                StreamEvent::Error(err.to_string()),
                cancel,
                shutdown,
            );
        }
    }
}

impl Drop for LoadedCosyVoice3 {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Ok(slot) = self.active_cancel.lock()
            && let Some(active) = slot.as_ref()
        {
            active.store(true, Ordering::Release);
        }
        let _ = self.handle.tx.try_send(CosyCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl LoadedModel for LoadedCosyVoice3 {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        std::collections::BTreeMap::from([("sample_rate".to_owned(), "24000Hz".to_owned())])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for Fun-CosyVoice 3.0 sharing the daemon's [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct CosyVoice3Loader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    voices_dir: Option<PathBuf>,
}

impl CosyVoice3Loader {
    /// Creates a new Fun-CosyVoice 3.0 loader bound to `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        voices_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            voices_dir,
        }
    }
}

impl ModelLoader for CosyVoice3Loader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let voices_dir = self.voices_dir.clone().unwrap_or_else(default_voices_dir);
        let loaded = LoadedCosyVoice3::spawn_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            Some(voices_dir),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Encoded synthesis response returned by [`synthesize_cosyvoice3`].
#[derive(Debug)]
pub struct CosyVoice3HttpOutcome {
    /// Encoded audio bytes (WAV or raw PCM16 LE).
    pub payload: Vec<u8>,
    /// HTTP MIME content type.
    pub content_type: &'static str,
    /// File extension for artifact storage.
    pub ext: &'static str,
    /// Native audio sample rate (`24_000` Hz).
    pub sample_rate: u32,
    /// Audio duration in milliseconds.
    pub duration_ms: u64,
    /// Synthesis wall time in milliseconds.
    pub elapsed_ms: u64,
    /// Real-time factor (`elapsed / duration`).
    pub rtf: f64,
    /// Speech tokens generated by the semantic LM.
    pub speech_tokens: usize,
}

/// Speed and pitch post-processing parameters for CosyVoice3 synthesis (reusing the same
/// Apple `AUNewTimePitch` / `AUVarispeed` + cross-platform fallback processor as VoxCPM2).
#[derive(Debug, Clone, Copy)]
pub struct CosyVoice3TimePitch {
    /// Playback speed multiplier (`0.5..=2.0`, default `1.0`).
    pub speed: f32,
    /// Preserve natural vocal pitch when changing `speed` (default `true`).
    pub preserve_pitch: bool,
    /// Pitch shift in semitones (`-6.0..=6.0`, default `0.0`).
    pub pitch_semitones: f32,
}

impl Default for CosyVoice3TimePitch {
    fn default() -> Self {
        Self {
            speed: 1.0,
            preserve_pitch: true,
            pitch_semitones: 0.0,
        }
    }
}

impl CosyVoice3TimePitch {
    /// Validates ranges and constructs a streaming time-pitch processor for `sample_rate`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3HttpError::BadRequest`] if `speed` or `pitch_semitones` is out of range,
    /// or [`CosyVoice3HttpError::Internal`] if AudioToolbox initialization fails.
    pub fn into_processor(
        self,
        sample_rate: u32,
    ) -> Result<StreamingTimePitch, CosyVoice3HttpError> {
        if !self.speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&self.speed) {
            return Err(CosyVoice3HttpError::BadRequest(format!(
                "`speed` must be in {MIN_SPEED}..={MAX_SPEED} for CosyVoice3"
            )));
        }
        if !self.pitch_semitones.is_finite()
            || !(MIN_PITCH_SEMITONES..=MAX_PITCH_SEMITONES).contains(&self.pitch_semitones)
        {
            return Err(CosyVoice3HttpError::BadRequest(format!(
                "`pitch_semitones` must be in {MIN_PITCH_SEMITONES}..={MAX_PITCH_SEMITONES} for \
                 CosyVoice3"
            )));
        }
        StreamingTimePitch::new(
            sample_rate,
            self.speed,
            self.preserve_pitch,
            self.pitch_semitones,
        )
        .map_err(|err| CosyVoice3HttpError::Internal(format!("time-pitch init failed: {err}")))
    }
}

/// Executes a `/v1/audio/speech` request against a resident [`CosyVoice3ActorHandle`].
///
/// # Errors
///
/// Returns an error description if synthesis or WAV encoding fails.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub async fn synthesize_cosyvoice3(
    handle: &CosyVoice3ActorHandle,
    request: SynthesisRequest,
    format: &str,
    time_pitch: CosyVoice3TimePitch,
    cancel: Arc<AtomicBool>,
) -> Result<CosyVoice3HttpOutcome, CosyVoice3HttpError> {
    if format != "wav" && format != "pcm" {
        return Err(CosyVoice3HttpError::BadRequest(format!(
            "unsupported response_format `{format}` for CosyVoice3 (supported: wav, pcm)"
        )));
    }
    let mut tp = time_pitch.into_processor(handle.sample_rate())?;
    let (mut pcm, stats) = handle.synthesize(request, cancel).await?;
    if !tp.is_passthrough() {
        let mut stretched = tp
            .push(&pcm)
            .map_err(|e| CosyVoice3HttpError::Internal(format!("time-pitch push failed: {e}")))?;
        let tail = tp
            .finish()
            .map_err(|e| CosyVoice3HttpError::Internal(format!("time-pitch finish failed: {e}")))?;
        stretched.extend_from_slice(&tail);
        let fade_samples = (stats.sample_rate as usize * 3) / 1000;
        apply_edge_fade(&mut stretched, fade_samples, fade_samples);
        pcm = stretched;
    }
    let duration_ms =
        ((pcm.len() as u64).saturating_mul(1_000)) / u64::from(stats.sample_rate.max(1));
    let elapsed_ms = stats.elapsed_ms.max(0.0).round() as u64;
    #[allow(clippy::cast_precision_loss)]
    let rtf = if duration_ms > 0 {
        stats.elapsed_ms / (duration_ms as f64)
    } else {
        stats.rtf
    };

    let (payload, content_type, ext) = match format {
        "pcm" => {
            let mut bytes = Vec::with_capacity(pcm.len() * 2);
            for s in &pcm {
                let v = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            (bytes, "audio/pcm", "pcm")
        }
        _ => {
            let wav = encode_wav_pcm16_bytes(&pcm, stats.sample_rate)
                .map_err(|e| CosyVoice3HttpError::Internal(format!("wav encode failed: {e}")))?;
            (wav, "audio/wav", "wav")
        }
    };

    Ok(CosyVoice3HttpOutcome {
        payload,
        content_type,
        ext,
        sample_rate: stats.sample_rate,
        duration_ms,
        elapsed_ms,
        rtf,
        speech_tokens: stats.speech_tokens,
    })
}
