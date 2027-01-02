//! On-demand Fun-CosyVoice 3.0 TTS loader, dedicated GPU OS Actor, `/v1/audio/speech` handler,
//! and native 24 kHz streaming support for unified `WS /v1/realtime` (`clade:DES-526`,
//! `clade:PLAN-120` Phase 5).
#![forbid(unsafe_code)]

use std::{
    ops::ControlFlow,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

use tensa_cosyvoice3::{
    BiStreamSession, CloseReason, CosyVoice3Engine, CosyVoice3Error, StreamEvent, SynthesisRequest,
    SynthesisStats, audio::encode_wav_pcm16_bytes,
};
use tensa_runtime::{ModelCapability, Result as RuntimeResult};
use tensa_voxcpm::core::{
    VoiceAudioKind, VoiceName, VoiceStore,
    audio::{
        MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED, StreamingTimePitch,
        apply_edge_fade,
    },
};
use tokio::sync::{mpsc, oneshot};

use crate::media_common::{
    actor_rpc, define_model_loader, f32_pcm_to_s16le, impl_loaded_model, send_stream_event_bounded,
    spawn_gpu_actor,
};

/// Slow-consumer backpressure ceiling before aborting a stalled stream (`clade:DES-526` §8 #6).
const STREAM_BACKPRESSURE_TIMEOUT: Duration = Duration::from_secs(10);

/// Default persistent directory for `.cv3_voice` speaker profiles.
#[must_use]
pub fn default_voices_dir() -> PathBuf {
    VoiceStore::default_dir().join("cosyvoice3")
}

fn read_voice_store_entry(store: &VoiceStore, voice_id: &str) -> Option<(Vec<u8>, Option<String>)> {
    let vname = VoiceName::parse(voice_id).ok()?;
    let audio = store
        .read_audio_bytes(&vname, VoiceAudioKind::Reference)
        .or_else(|_| store.read_audio_bytes(&vname, VoiceAudioKind::Prompt))
        .ok()?;
    let prompt_text = store.get(&vname).ok().and_then(|m| m.prompt_text);
    Some((audio, prompt_text))
}

/// Resolves a saved voice's reference WAV bytes + optional transcript from the shared
/// [`VoiceStore`] when not yet cached in `.cv3_voice`.
pub async fn load_voice_store_fallback(voice_id: &str) -> Option<(Vec<u8>, Option<String>)> {
    let voice_id = voice_id.to_owned();
    tokio::task::spawn_blocking(move || {
        let store = VoiceStore::open(VoiceStore::default_dir()).ok()?;
        read_voice_store_entry(&store, &voice_id)
    })
    .await
    .ok()
    .flatten()
}

/// Resolves a default saved voice for sessions (such as `WS /v1/realtime`) that omit an explicit
/// `voice` parameter.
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
                && let Some((audio, prompt_text)) = read_voice_store_entry(s, vid)
            {
                return Some((vid.to_owned(), Some(audio), prompt_text));
            }
            cv3_dir
                .join(format!("{vid}.cv3_voice"))
                .is_file()
                .then(|| (vid.to_owned(), None, None))
        };

        if let Some(found) = env_voice.as_deref().and_then(try_voice_id) {
            return Some(found);
        }
        if let Some(found) = try_voice_id("default") {
            return Some(found);
        }
        if let Some(ref s) = store
            && let Ok(mut list) = s.list()
        {
            list.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
            if let Some(found) = list
                .into_iter()
                .find_map(|item| try_voice_id(item.name.as_str()))
            {
                return Some(found);
            }
        }
        #[allow(clippy::disallowed_methods)] // executed inside tokio::task::spawn_blocking
        let mut stems: Vec<String> = std::fs::read_dir(&cv3_dir)
            .ok()?
            .filter_map(Result::ok)
            .filter_map(|e| {
                let p = e.path();
                (p.extension().and_then(|ext| ext.to_str()) == Some("cv3_voice"))
                    .then(|| p.file_stem().and_then(|s| s.to_str()).map(str::to_owned))
                    .flatten()
            })
            .collect();
        stems.sort();
        stems.into_iter().next().map(|first| (first, None, None))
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
    /// Returns [`CosyVoice3HttpError`] if the worker stopped, validation fails, or synthesis fails.
    pub async fn synthesize(
        &self,
        request: SynthesisRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<(Vec<f32>, SynthesisStats), CosyVoice3HttpError> {
        actor_rpc(
            &self.tx,
            "CosyVoice3",
            |reply| CosyCommand::Synthesize {
                request: Box::new(request),
                cancel,
                reply,
            },
            CosyVoice3HttpError::Internal,
        )
        .await
    }

    /// Symmetrically deletes a cached `.cv3_voice` profile from the actor's memory and disk cache.
    ///
    /// # Errors
    /// Returns an error string if the worker stopped or deletion fails.
    pub async fn delete_voice(&self, voice_id: String) -> Result<bool, String> {
        actor_rpc(
            &self.tx,
            "CosyVoice3",
            |reply| CosyCommand::DeleteVoice { voice_id, reply },
            |e| e,
        )
        .await
    }

    /// Starts native 24 kHz chunked streaming synthesis on the dedicated GPU actor thread.
    ///
    /// # Errors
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

struct ActiveCancelSlot<'a>(&'a Mutex<Option<Arc<AtomicBool>>>);

impl<'a> ActiveCancelSlot<'a> {
    fn arm(
        slot: &'a Mutex<Option<Arc<AtomicBool>>>,
        cancel: &Arc<AtomicBool>,
        shutdown: &AtomicBool,
    ) -> Self {
        if let Ok(mut guard) = slot.lock() {
            *guard = Some(Arc::clone(cancel));
        }
        if shutdown.load(Ordering::Acquire) {
            cancel.store(true, Ordering::Release);
        }
        Self(slot)
    }
}

impl Drop for ActiveCancelSlot<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.0.lock() {
            *guard = None;
        }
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
    /// Returns [`RuntimeError::LoadFailed`] on weight load or thread spawn failure.
    pub fn spawn_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        voices_dir: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let active_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));
        let active_cancel_bg = Arc::clone(&active_cancel);

        let actor = spawn_gpu_actor(
            backend,
            &model_id,
            "cosyvoice3-gpu",
            move |backend| {
                #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
                let engine = CosyVoice3Engine::from_pretrained_metal(
                    Arc::clone(backend),
                    &model_dir,
                    voices_dir,
                )
                .map_err(|e| e.to_string())?;
                #[cfg(feature = "cuda")]
                let engine = CosyVoice3Engine::from_pretrained_cuda(
                    Arc::clone(backend),
                    &model_dir,
                    voices_dir,
                )
                .map_err(|e| e.to_string())?;
                #[cfg(not(any(target_os = "macos", target_os = "ios", feature = "cuda")))]
                let engine = CosyVoice3Engine::from_pretrained(&model_dir, voices_dir)
                    .map_err(|e| e.to_string())?;

                let mem = engine.residency_bytes().max(estimated_floor_bytes);
                let sr = engine.sample_rate();
                tracing::info!(
                    backend = engine.backend_name(),
                    residency_mib = mem / (1024 * 1024),
                    "cosyvoice3-gpu actor loaded checkpoint onto GPU"
                );
                Ok((engine, (mem, sr)))
            },
            move |engine, cmd, shutdown_bg| match cmd {
                CosyCommand::Shutdown => false,
                CosyCommand::Synthesize {
                    request,
                    cancel,
                    reply,
                } => {
                    let _guard = ActiveCancelSlot::arm(&active_cancel_bg, &cancel, shutdown_bg);
                    let res = engine.synthesize(&request, &cancel).map_err(|e| match e {
                        CosyVoice3Error::Validation { .. } | CosyVoice3Error::Audio(_) => {
                            CosyVoice3HttpError::BadRequest(e.to_string())
                        }
                        other => CosyVoice3HttpError::Internal(other.to_string()),
                    });
                    let _ = reply.send(res);
                    true
                }
                CosyCommand::SynthesizeStream {
                    request,
                    cancel,
                    stream_tx,
                } => {
                    let _guard = ActiveCancelSlot::arm(&active_cancel_bg, &cancel, shutdown_bg);
                    run_streaming_command(engine, &request, &cancel, shutdown_bg, &stream_tx);
                    true
                }
                CosyCommand::DeleteVoice { voice_id, reply } => {
                    let _ = reply.send(
                        engine
                            .delete_voice_profile(&voice_id)
                            .map_err(|e| e.to_string()),
                    );
                    true
                }
            },
        )?;

        let (memory_bytes, sample_rate) = actor.ready;
        Ok(Self {
            handle: CosyVoice3ActorHandle {
                tx: actor.tx,
                sample_rate,
                model_id,
            },
            shutdown: actor.shutdown,
            active_cancel,
            join: Some(actor.join),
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

fn run_streaming_command(
    engine: &mut CosyVoice3Engine,
    request: &SynthesisRequest,
    cancel: &AtomicBool,
    shutdown: &AtomicBool,
    stream_tx: &mpsc::Sender<StreamEvent>,
) {
    let send_evt = |evt: StreamEvent| {
        send_stream_event_bounded(
            stream_tx,
            evt,
            Some(cancel),
            shutdown,
            STREAM_BACKPRESSURE_TIMEOUT,
        )
    };
    let is_aborted = || shutdown.load(Ordering::Acquire) || cancel.load(Ordering::Acquire);
    let consumer_alive = std::cell::Cell::new(true);

    let mut run = || -> Result<Option<SynthesisStats>, CosyVoice3Error> {
        let profile = engine.resolve_voice_profile(request)?;
        let mut sess = BiStreamSession::open(
            engine,
            profile,
            request.prompt_text.as_deref(),
            request.instruct.as_deref(),
            request.sampling.clone(),
            request.seed,
        )?;
        if is_aborted() {
            sess.abort(CloseReason::Cancelled);
            return Ok(None);
        }
        let mut forward = |chunk| {
            if send_evt(StreamEvent::Chunk(chunk)) {
                ControlFlow::Continue(())
            } else {
                consumer_alive.set(false);
                let reason = if is_aborted() {
                    CloseReason::Cancelled
                } else {
                    tracing::warn!("cosyvoice3-gpu stream consumer exceeded 10 s backpressure cap");
                    CloseReason::SlowConsumer
                };
                ControlFlow::Break(reason)
            }
        };
        sess.push_text_with(engine, &request.text, cancel, &mut forward)?;
        if !consumer_alive.get() {
            return Ok(None);
        }
        sess.begin_drain()?;
        let stats = sess.finish_with(engine, cancel, &mut forward)?;
        Ok(consumer_alive.get().then_some(stats))
    };

    match run() {
        Ok(Some(stats)) => {
            let _ = send_evt(StreamEvent::Done(stats));
        }
        Ok(None) => {}
        Err(err) => {
            let _ = send_evt(StreamEvent::Error(err.to_string()));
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

impl_loaded_model!(LoadedCosyVoice3, |_s| {
    std::collections::BTreeMap::from([("sample_rate".to_owned(), "24000Hz".to_owned())])
});

define_model_loader! {
    /// On-demand [`tensa_runtime::ModelLoader`] for Fun-CosyVoice 3.0 sharing the daemon's
    /// [`tensa::DefaultBackend`].
    pub struct CosyVoice3Loader {
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        voices_dir: Option<PathBuf>,
    }
    load(this, desc) => {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| this.model_dir.clone());
        let voices_dir = this.voices_dir.clone().unwrap_or_else(default_voices_dir);
        LoadedCosyVoice3::spawn_on(
            Arc::clone(&this.backend),
            desc.id.clone(),
            dir,
            Some(voices_dir),
            desc.estimated_bytes,
        )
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

    let (payload, content_type, ext) = if format == "pcm" {
        (f32_pcm_to_s16le(&pcm), "audio/pcm", "pcm")
    } else {
        let wav = encode_wav_pcm16_bytes(&pcm, stats.sample_rate)
            .map_err(|e| CosyVoice3HttpError::Internal(format!("wav encode failed: {e}")))?;
        (wav, "audio/wav", "wav")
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
