//! On-demand VoxCPM2 TTS loader and OpenAI-compatible HTTP endpoints (`/v1/audio/speech`,
//! `/v1/audio/voices`) backed by [`tensa_runtime::ModelManager`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use axum::{
    Json, Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post, put},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use futures_util::StreamExt as _;
use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    TensaServerState,
    routes::{api_error, error_response, parse_keep_alive_header},
};
use tensa_voxcpm::core::{
    BUILTIN_PRESETS, ClipId, DatasetName, DatasetStore, GenerationStats, RecordingStyle,
    SaveVoiceInput, StreamEvent, SynthesisRequest, VoiceAudioKind, VoiceName, VoicePrompt,
    VoiceStore, VoxCpm2Model,
    audio::encode_wav_pcm16_bytes,
    model::{MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES},
    presets::find_preset,
    text::chunk_text,
};
use tokio::sync::{mpsc, oneshot};

/// Maximum single base64 voice prompt payload (20 MiB raw audio).
const MAX_VOICE_PROMPT_BYTES: usize = 20 * 1024 * 1024;

/// Commands handled by the dedicated `voxcpm-tts-gpu` OS worker thread.
enum TtsCommand {
    Synthesize {
        request: Box<SynthesisRequest>,
        reply: oneshot::Sender<Result<(Vec<f32>, GenerationStats), String>>,
    },
    SynthesizeStream {
        request: Box<SynthesisRequest>,
        stream_tx: mpsc::Sender<StreamEvent>,
    },
    Shutdown,
}

/// Cloneable async handle to an active VoxCPM2 GPU worker thread.
#[derive(Debug, Clone)]
pub struct TtsActorHandle {
    tx: mpsc::Sender<TtsCommand>,
    sample_rate: u32,
    model_id: String,
}

impl TtsActorHandle {
    /// Output PCM sample rate in Hz (48 000 for VoxCPM2).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Model identifier reported by this worker.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Synthesizes full mono `f32` PCM samples on the GPU worker thread.
    pub async fn synthesize(
        &self,
        request: SynthesisRequest,
    ) -> Result<(Vec<f32>, GenerationStats), String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(TtsCommand::Synthesize {
                request: Box::new(request),
                reply: tx,
            })
            .await
            .map_err(|_| "TTS GPU worker stopped".to_owned())?;
        rx.await
            .map_err(|_| "TTS GPU worker dropped reply".to_owned())?
    }

    /// Starts streaming chunked synthesis on the GPU worker thread.
    pub async fn synthesize_stream(
        &self,
        request: SynthesisRequest,
    ) -> Result<mpsc::Receiver<StreamEvent>, String> {
        let (stream_tx, stream_rx) = mpsc::channel(8);
        self.tx
            .send(TtsCommand::SynthesizeStream {
                request: Box::new(request),
                stream_tx,
            })
            .await
            .map_err(|_| "TTS GPU worker stopped".to_owned())?;
        Ok(stream_rx)
    }
}

/// Resident VoxCPM2 synthesis engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle signals explicit shutdown, joins the dedicated `voxcpm-tts-gpu` thread,
/// and reclaims all Metal buffers and residency sets inside `with_autoreleasepool`.
#[derive(Debug)]
pub struct LoadedVoxCpm {
    handle: TtsActorHandle,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    has_lora: bool,
}

impl LoadedVoxCpm {
    /// Spawns a dedicated `voxcpm-tts-gpu` OS thread that loads `model_spec` onto `backend`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if loading or thread spawn fails.
    pub fn spawn_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_spec: String,
        lora_path: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let has_lora = lora_path.is_some();
        let (tx, mut rx) = mpsc::channel::<TtsCommand>(16);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(u64, u32), String>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);

        let join = thread::Builder::new()
            .name("voxcpm-tts-gpu".to_owned())
            .spawn(move || {
                let model =
                    match VoxCpm2Model::from_pretrained_on(Arc::clone(&backend), &model_spec) {
                        Ok(mut m) => {
                            if let Some(ref lora) = lora_path
                                && let Err(err) = m.load_lora(lora)
                            {
                                backend.with_autoreleasepool(|| drop(m));
                                let _ = ready_tx.send(Err(format!("failed to load LoRA: {err}")));
                                return;
                            }
                            let mem = m.residency_bytes().max(estimated_floor_bytes);
                            let sr = m.sample_rate();
                            if ready_tx.send(Ok((mem, sr))).is_err() {
                                backend.with_autoreleasepool(|| drop(m));
                                return;
                            }
                            m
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
                        TtsCommand::Shutdown => break,
                        TtsCommand::Synthesize { request, reply } => {
                            let res = model.synthesize(&request).map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        TtsCommand::SynthesizeStream { request, stream_tx } => {
                            let res = model.synthesize_streaming(&request, |chunk| {
                                if shutdown_bg.load(Ordering::Acquire) {
                                    return false;
                                }
                                stream_tx.blocking_send(StreamEvent::Chunk(chunk)).is_ok()
                            });
                            match res {
                                Ok(stats) => {
                                    let _ = stream_tx.blocking_send(StreamEvent::Done(stats));
                                }
                                Err(err) => {
                                    let _ = stream_tx.blocking_send(StreamEvent::Error(err));
                                }
                            }
                        }
                    }
                }

                backend.with_autoreleasepool(|| {
                    drop(model);
                });
                tracing::info!(
                    allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                    "voxcpm-tts-gpu actor shut down cleanly and reclaimed GPU memory"
                );
            })
            .map_err(|err| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to spawn voxcpm-tts-gpu thread: {err}"),
            })?;

        let (memory_bytes, sample_rate) = ready_rx
            .blocking_recv()
            .map_err(|_| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: "voxcpm-tts-gpu thread exited before readiness".to_owned(),
            })?
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;

        Ok(Self {
            handle: TtsActorHandle {
                tx,
                sample_rate,
                model_id,
            },
            shutdown,
            join: Some(join),
            memory_bytes,
            capabilities: vec![ModelCapability::Tts],
            has_lora,
        })
    }

    /// Clones the async [`TtsActorHandle`].
    #[must_use]
    pub fn handle(&self) -> TtsActorHandle {
        self.handle.clone()
    }
}

impl Drop for LoadedVoxCpm {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self.handle.tx.try_send(TtsCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl LoadedModel for LoadedVoxCpm {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        let mut meta = std::collections::BTreeMap::new();
        meta.insert(
            "sample_rate".to_owned(),
            format!("{}Hz", self.handle.sample_rate),
        );
        if self.has_lora {
            meta.insert("lora".to_owned(), "mounted".to_owned());
        }
        meta
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for VoxCPM2 sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct VoxCpmLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_spec: String,
    lora_path: Option<PathBuf>,
}

impl VoxCpmLoader {
    /// Creates a new on-demand VoxCPM2 loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_spec: String,
        lora_path: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_spec,
            lora_path,
        }
    }
}

impl ModelLoader for VoxCpmLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let spec = desc
            .source_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| self.model_spec.clone());
        let loaded = LoadedVoxCpm::spawn_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            spec,
            self.lora_path.clone(),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` TTS sub-router (`/audio/speech`, `/audio/voices*`, `/audio/chunk-preview`,
/// `/audio/datasets*`, `/audio/indextts/stream`, `/audio/annotate`).
pub fn build_tts_v1_router(state: TensaServerState) -> Router {
    let router = Router::new()
        .route("/audio/speech", post(handle_audio_speech))
        .route("/audio/chunk-preview", post(handle_chunk_preview))
        .route(
            "/audio/voices",
            get(handle_list_voices).post(handle_save_voice),
        )
        .route(
            "/audio/voices/{name}",
            get(handle_get_voice).delete(handle_delete_voice),
        )
        .route(
            "/audio/voices/{name}/audio/{kind}",
            get(handle_get_voice_audio),
        )
        .route(
            "/audio/datasets",
            get(handle_list_datasets).post(handle_create_dataset),
        )
        .route(
            "/audio/datasets/{name}",
            get(handle_get_dataset).delete(handle_delete_dataset),
        )
        .route(
            "/audio/datasets/{name}/clips",
            post(handle_add_dataset_clips),
        )
        .route(
            "/audio/datasets/{name}/clips/{clip_id}",
            put(handle_update_dataset_clip).delete(handle_delete_dataset_clip),
        )
        .route(
            "/audio/datasets/{name}/clips/{clip_id}/audio",
            get(handle_get_dataset_clip_audio)
                .post(handle_save_dataset_clip_audio)
                .delete(handle_clear_dataset_clip_audio),
        )
        .route("/audio/datasets/{name}/export", post(handle_export_dataset));

    #[cfg(feature = "indextts")]
    let router = router
        .route("/audio/indextts/stream", post(handle_indextts_stream))
        .route("/audio/annotate", post(handle_indextts_annotate));

    #[cfg(feature = "f5tts")]
    let router = router
        .route(
            "/audio/f5tts/voices",
            get(crate::f5tts::handle_list_f5tts_voices).post(crate::f5tts::handle_save_f5tts_voice),
        )
        .route(
            "/audio/f5tts/voices/{name}",
            axum::routing::delete(crate::f5tts::handle_delete_f5tts_voice),
        )
        .route(
            "/audio/f5tts/voices/{name}/audio",
            get(crate::f5tts::handle_get_f5tts_voice_audio),
        );

    router.with_state(state)
}

fn resolve_tts_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    tensa_server::routes::resolve_model_for_capability(
        state,
        requested,
        ModelCapability::Tts,
        "tts_model_unavailable",
        "no TTS model is registered on this tensa daemon; run `tensa pull voxcpm` and restart \
         `tensa serve`",
    )
}

async fn acquire_tts_lease(
    state: &TensaServerState,
    headers: &HeaderMap,
    requested_model: Option<&str>,
) -> Result<(String, tensa_runtime::ModelLease), Response> {
    let model_id = resolve_tts_model_id(state, requested_model)?;
    let opts = AcquireOptions {
        keep_alive: parse_keep_alive_header(headers),
        ..AcquireOptions::default()
    };
    let lease = state
        .models
        .acquire(&model_id, opts)
        .await
        .map_err(error_response)?;
    Ok((model_id, lease))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpeechRequest {
    #[serde(default)]
    model: Option<String>,
    /// Text to synthesize (OpenAI `input` or alias `text`).
    #[serde(alias = "text")]
    input: String,
    /// Built-in preset ID or saved voice library name.
    #[serde(default)]
    voice: Option<String>,
    /// Explicit built-in Voice Design preset ID (optional; merges with `instruct` when both set).
    #[serde(default)]
    preset: Option<String>,
    /// Output format: `wav` (default) or `pcm` (48 kHz mono signed 16-bit LE).
    #[serde(default = "default_wav", alias = "response_format")]
    response_format: String,
    /// Playback speed multiplier (`0.5..=2.0` for VoxCPM2, `0.25..=4.0` for IndexTTS, default
    /// `1.0`).
    #[serde(default = "default_speed")]
    speed: f32,
    /// Pitch shift in semitones (`-6.0..=+6.0`, default `0.0`).
    #[serde(default, alias = "pitch_semitones")]
    pitch_semitones: f32,
    /// Preserve pitch when `speed != 1.0` (default `true`).
    #[serde(default = "default_true", alias = "preserve_pitch")]
    preserve_pitch: bool,
    /// Optional natural-language style / voice-design instruction.
    #[serde(default)]
    instruct: Option<String>,
    /// Optional CFM guidance scale (`0.5..=6.0`, default `2.0`).
    #[serde(default, alias = "cfg_value", alias = "cfg")]
    cfg_value: Option<f32>,
    /// Optional CFM ODE steps (`1..=50`, default `10`).
    #[serde(default, alias = "inference_timesteps", alias = "steps")]
    inference_timesteps: Option<usize>,
    /// Enable CFG-Zero* projection scaling for VoxCPM2 (default `true`).
    #[serde(default, alias = "use_cfg_zero_star")]
    use_cfg_zero_star: Option<bool>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    seed: Option<u64>,
    /// Optional max audio patches per chunk for VoxCPM2 (`10..=8192`).
    #[serde(default, alias = "max_tokens")]
    max_tokens: Option<usize>,
    /// Enable punctuation auto-chunking for VoxCPM2 (default `true`).
    #[serde(default, alias = "auto_chunk")]
    auto_chunk: Option<bool>,
    /// Weighted length threshold per chunk for VoxCPM2 (`40..=1000`, default `180`).
    #[serde(default, alias = "chunk_max_units")]
    chunk_max_units: Option<usize>,
    /// Streaming chunk patches for VoxCPM2 (`1..=8`, default `2`).
    #[serde(default, alias = "stream_chunk_patches")]
    stream_chunk_patches: Option<usize>,
    /// Normalize Markdown/symbols before VoxCPM2 synthesis (default `true`).
    #[serde(default, alias = "normalize_text")]
    normalize_text: Option<bool>,
    /// Retry badcase segments for VoxCPM2 (default `true`).
    #[serde(default, alias = "retry_badcase")]
    retry_badcase: Option<bool>,
    /// Trim leading/trailing silence on reference audio via VAD (default `true`).
    #[serde(default, alias = "trim_silence_vad")]
    trim_silence_vad: Option<bool>,
    /// Optional base64-encoded WAV reference voice for zero-shot cloning.
    #[serde(default, alias = "ref_audio_base64", alias = "refAudioWavBase64")]
    ref_audio_base64: Option<String>,
    /// Optional base64-encoded WAV prompt audio for continuation ("Ultimate Cloning").
    #[serde(default, alias = "prompt_audio_base64", alias = "promptAudioWavBase64")]
    prompt_audio_base64: Option<String>,
    /// Verbatim transcript corresponding to `prompt_audio_base64`.
    #[serde(default, alias = "prompt_text")]
    prompt_text: Option<String>,
    /// Stream raw 48 kHz mono s16le PCM chunks as they are generated.
    #[serde(default)]
    stream: bool,
    /// Save synthesized WAV to `ArtifactStore` history (defaults to `true` for non-streaming WAV).
    #[serde(default, alias = "save_artifact")]
    save_artifact: Option<bool>,
    /// Optional 8-class emotion vector for IndexTTS-2.5
    /// (`[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`).
    #[serde(default, alias = "emo_vec", alias = "emo_vector")]
    emo_vector: Option<[f32; 8]>,
    /// Optional compact emotion spec string for IndexTTS-2.5 (e.g.
    /// `"melancholic:0.45,calm:0.25"`).
    #[serde(default)]
    emo: Option<String>,
    /// Optional emotion blending multiplier for IndexTTS-2.5 (`0.0..=2.0`, default `1.0`).
    #[serde(default, alias = "emo_alpha")]
    emo_alpha: Option<f32>,
    /// Optional base64-encoded emotion reference audio for IndexTTS-2.5.
    #[serde(default, alias = "emo_audio_base64")]
    emo_audio_base64: Option<String>,
    /// Optional paragraph pause in ms for IndexTTS-2.5 (`0..=5000`, default `600`).
    #[serde(default, alias = "paragraph_pause_ms")]
    paragraph_pause_ms: Option<u32>,
    /// Optional output sample rate for IndexTTS-2.5 (`22050` or `48000`).
    #[serde(default, alias = "sample_rate")]
    sample_rate: Option<u32>,
    /// Optional cross-segment prosody continuity for IndexTTS-2.5.
    #[serde(default)]
    continuity: bool,
    /// Optional greedy decoding toggle for IndexTTS-2.5.
    #[serde(default)]
    greedy: bool,
    /// Optional sampling temperature (`0.05..=2.0`).
    #[serde(default)]
    temperature: Option<f32>,
    /// Optional GPT top-k for IndexTTS-2.5 (`0..=8194`, default `3`).
    #[serde(default, alias = "top_k")]
    top_k: Option<u32>,
    /// Optional explicit language hint (`zh`, `en`, `zh/en`, `yue`, `ja`, `es`, `ar`).
    #[serde(default, alias = "lang")]
    language: Option<String>,
    /// Optional verbatim transcript matching `ref_audio_base64` for F5-TTS zero-shot cloning.
    #[serde(default, alias = "ref_text")]
    ref_text: Option<String>,
    /// Optional Sway sampling coefficient for F5-TTS (default `-1.0`).
    #[serde(default)]
    sway: Option<f32>,
    /// Enable official F5-TTS EPSS step schedule (default `true`).
    #[serde(default, alias = "use_epss", alias = "epss")]
    use_epss: Option<bool>,
    /// Number of final F5-TTS ODE steps to skip CFG (`B=1` conditional-only, default `0`).
    #[serde(default, alias = "cfg_skip_tail")]
    cfg_skip_tail: Option<usize>,
    /// TeaCache relative-L1 skip threshold for F5-TTS (`0.0` disables, typical `0.10..=0.16`).
    #[serde(default, alias = "tea_cache_thresh")]
    tea_cache_thresh: Option<f32>,
}

fn default_wav() -> String {
    "wav".to_owned()
}

const fn default_speed() -> f32 {
    1.0
}

const fn default_true() -> bool {
    true
}

fn decode_optional_audio_b64(raw: Option<&str>) -> Result<Option<Vec<u8>>, Response> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let payload = s.split_once(',').map_or(s, |(_, rhs)| rhs.trim());
    let bytes = BASE64.decode(payload).map_err(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_base64",
            "audio base64 field is malformed",
        )
    })?;
    if bytes.len() > MAX_VOICE_PROMPT_BYTES {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            "voice prompt audio exceeds 20 MiB limit",
        ));
    }
    Ok(Some(bytes))
}

fn f32_pcm_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let i16_val = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&i16_val.to_le_bytes());
    }
    out
}

/// `POST /v1/audio/speech` — OpenAI-compatible TTS + voice cloning endpoint.
async fn handle_audio_speech(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let text = req.input.trim();
    if text.is_empty() || text.len() > MAX_TEXT_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_input",
            format!("`input` must be non-empty and <= {MAX_TEXT_BYTES} bytes"),
        );
    }
    if let Some(ref inst) = req.instruct
        && inst.len() > MAX_INSTRUCT_BYTES
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_instruct",
            format!("`instruct` exceeds {MAX_INSTRUCT_BYTES} bytes"),
        );
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_speed",
            "`speed` must be in 0.25..=4.0",
        );
    }
    if !(-6.0..=6.0).contains(&req.pitch_semitones) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_pitch",
            "`pitch_semitones` must be in -6.0..=6.0",
        );
    }

    let ref_wav = match decode_optional_audio_b64(req.ref_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let prompt_wav = match decode_optional_audio_b64(req.prompt_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let emo_wav = match decode_optional_audio_b64(req.emo_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    let (model_id, lease) = match acquire_tts_lease(
        &state,
        &headers,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
    )
    .await
    {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };

    #[cfg(feature = "f5tts")]
    if let Some(loaded_f5) = lease.downcast_ref::<crate::f5tts::LoadedF5Tts>() {
        let handle = loaded_f5.handle();
        let format = req.response_format.trim().to_ascii_lowercase();
        let inline_ref_text = req.ref_text.as_deref().or(req.prompt_text.as_deref());
        let f5_params = crate::f5tts::F5SynthParams {
            text,
            voice: req.voice.as_deref(),
            ref_wav: ref_wav.as_deref().or(prompt_wav.as_deref()),
            ref_text: inline_ref_text,
            steps: req.inference_timesteps.unwrap_or(16),
            use_epss: req.use_epss.unwrap_or(true),
            cfg: req.cfg_value.unwrap_or(2.0),
            cfg_skip_tail: req.cfg_skip_tail.unwrap_or(0),
            tea_cache_thresh: req.tea_cache_thresh.unwrap_or(0.0),
            sway: req.sway.unwrap_or(-1.0),
            speed: req.speed,
            auto_chunk: req.auto_chunk.unwrap_or(true),
            chunk_max_units: req.chunk_max_units.unwrap_or(0),
            seed: req.seed.unwrap_or(42),
            format: &format,
        };
        if req.stream {
            let stream_rx = match crate::f5tts::synthesize_f5tts_stream(&handle, f5_params).await {
                Ok(rx) => rx,
                Err(err) => return api_error(StatusCode::BAD_REQUEST, "tts_failed", err),
            };
            let byte_stream = futures_util::stream::unfold(
                (stream_rx, Some(lease)),
                |(mut rx, lease_guard)| async move {
                    match rx.recv().await {
                        Some(crate::f5tts::F5StreamEvent::Chunk(samples)) => {
                            let bytes = f32_pcm_to_s16le(&samples);
                            Some((Ok::<_, std::io::Error>(bytes), (rx, lease_guard)))
                        }
                        Some(crate::f5tts::F5StreamEvent::Error(err)) => {
                            drop(lease_guard);
                            Some((Err(std::io::Error::other(err)), (rx, None)))
                        }
                        Some(crate::f5tts::F5StreamEvent::Done) | None => {
                            drop(lease_guard);
                            None
                        }
                    }
                },
            )
            .boxed();

            let sr = tensa_f5_tts::TARGET_SR;
            let mut resp = Response::new(Body::from_stream(byte_stream));
            if let Ok(ct) =
                HeaderValue::from_str(&format!("audio/pcm; rate={sr}; channels=1; format=s16le"))
            {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            if let Ok(sr_hdr) = HeaderValue::from_str(&sr.to_string()) {
                resp.headers_mut().insert("x-audio-sample-rate", sr_hdr);
            }
            return resp;
        }
        let outcome = match crate::f5tts::synthesize_f5tts(&handle, f5_params).await {
            Ok(out) => out,
            Err(err) => return api_error(StatusCode::BAD_REQUEST, "tts_failed", err),
        };
        drop(lease);

        let duration_ms = (outcome.stats.duration_secs * 1000.0).round() as u64;
        let artifact_id = if outcome.ext == "wav" && req.save_artifact.unwrap_or(true) {
            let preview: String = text.chars().take(120).collect();
            let meta_json = serde_json::json!({
                "engine": "f5tts",
                "voice": req.voice,
                "hasLora": outcome.stats.has_lora,
                "steps": outcome.stats.steps,
                "chunks": outcome.stats.chunks,
                "cfg": req.cfg_value.unwrap_or(2.0),
                "speed": req.speed,
                "sampleRate": outcome.stats.sample_rate,
                "durationSecs": outcome.stats.duration_secs,
                "durationMs": duration_ms,
                "rtf": outcome.stats.rtf,
                "elapsedMs": outcome.stats.elapsed_ms,
            });
            state
                .artifacts
                .put_bytes_with_metadata(
                    ModelCapability::Tts,
                    &model_id,
                    outcome.content_type,
                    outcome.ext,
                    &preview,
                    &outcome.payload,
                    Some(meta_json),
                )
                .await
                .ok()
                .map(|meta| meta.id)
        } else {
            None
        };

        let mut resp = (
            [(header::CONTENT_TYPE, outcome.content_type)],
            outcome.payload,
        )
            .into_response();
        if let Ok(sr) = HeaderValue::from_str(&outcome.stats.sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        if let Ok(dur) = HeaderValue::from_str(&duration_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-duration-ms", dur);
        }
        if let Ok(elapsed) = HeaderValue::from_str(&outcome.stats.elapsed_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
        }
        if let Ok(rtf) = HeaderValue::from_str(&format!("{:.3}", outcome.stats.rtf)) {
            resp.headers_mut().insert("x-tensa-rtf", rtf);
        }
        if let Ok(chunks) = HeaderValue::from_str(&outcome.stats.chunks.to_string()) {
            resp.headers_mut().insert("x-tensa-chunks", chunks);
        }
        if let Some(id) = artifact_id
            && let Ok(val) = HeaderValue::from_str(&id)
        {
            resp.headers_mut().insert("x-tensa-artifact-id", val);
        }
        return resp;
    }

    #[cfg(feature = "indextts")]
    if let Some(loaded_itts) = lease.downcast_ref::<crate::indextts::LoadedIndexTts>() {
        let engine = loaded_itts.engine();
        let format = req.response_format.trim().to_ascii_lowercase();
        let outcome = match crate::indextts::synthesize_indextts(
            &engine,
            crate::indextts::IndexTtsSynthParams {
                text,
                voice: req.voice.as_deref(),
                ref_wav: ref_wav.as_deref(),
                emo_wav: emo_wav.as_deref(),
                emo_vector: req.emo_vector,
                emo_spec: req.emo.as_deref(),
                emo_alpha: req.emo_alpha,
                speed: req.speed,
                paragraph_pause_ms: req.paragraph_pause_ms,
                sample_rate: req.sample_rate,
                continuity: req.continuity,
                temperature: req.temperature,
                top_k: req.top_k,
                seed: req.seed,
                greedy: req.greedy,
                language: req.language.as_deref(),
                format: &format,
            },
        )
        .await
        {
            Ok(out) => out,
            Err(err) => return api_error(StatusCode::BAD_REQUEST, "tts_failed", err),
        };
        drop(lease);

        let artifact_id = if outcome.ext == "wav" && req.save_artifact.unwrap_or(true) {
            let preview: String = text.chars().take(120).collect();
            let meta_json = serde_json::json!({
                "engine": "indextts",
                "voice": req.voice,
                "language": req.language,
                "speed": req.speed,
                "sampleRate": outcome.sample_rate,
                "durationMs": outcome.duration_ms,
                "elapsedMs": outcome.elapsed_ms,
            });
            state
                .artifacts
                .put_bytes_with_metadata(
                    ModelCapability::Tts,
                    &model_id,
                    outcome.content_type,
                    outcome.ext,
                    &preview,
                    &outcome.payload,
                    Some(meta_json),
                )
                .await
                .ok()
                .map(|meta| meta.id)
        } else {
            None
        };

        let mut resp = (
            [(header::CONTENT_TYPE, outcome.content_type)],
            outcome.payload,
        )
            .into_response();
        if let Ok(sr) = HeaderValue::from_str(&outcome.sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        if let Ok(dur) = HeaderValue::from_str(&outcome.duration_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-duration-ms", dur);
        }
        if let Ok(elapsed) = HeaderValue::from_str(&outcome.elapsed_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
        }
        if let Some(id) = artifact_id
            && let Ok(val) = HeaderValue::from_str(&id)
        {
            resp.headers_mut().insert("x-tensa-artifact-id", val);
        }
        return resp;
    }

    #[cfg(feature = "cosyvoice3")]
    if let Some(loaded_cv3) = lease.downcast_ref::<crate::cosyvoice3::LoadedCosyVoice3>() {
        struct CancelOnDrop(Arc<AtomicBool>);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let handle = loaded_cv3.handle();
        let voice_id = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let instruct = req
            .instruct
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let sampling = req.top_k.map(|k| {
            let mut s = tensa_cosyvoice3::config::SamplingConfig::default();
            s.top_k = (k as usize).clamp(1, 256);
            s
        });
        let mut ref_audio_bytes = ref_wav.or(prompt_wav);
        let mut prompt_text = req.prompt_text.clone();
        if ref_audio_bytes.is_none()
            && let Some(ref vid) = voice_id
            && let Some((wav, saved_prompt)) =
                crate::cosyvoice3::load_voice_store_fallback(vid).await
        {
            ref_audio_bytes = Some(wav);
            if prompt_text.is_none() {
                prompt_text = saved_prompt;
            }
        }
        let cv3_req = tensa_cosyvoice3::SynthesisRequest {
            text: text.to_owned(),
            voice_id,
            ref_audio_bytes,
            prompt_text,
            instruct: instruct.clone(),
            sampling,
            seed: req.seed.unwrap_or(1986),
        };
        let sample_rate = handle.sample_rate();
        let time_pitch = crate::cosyvoice3::CosyVoice3TimePitch {
            speed: req.speed,
            preserve_pitch: req.preserve_pitch,
            pitch_semitones: req.pitch_semitones,
        };

        if req.stream {
            let time_pitch_proc = match time_pitch.into_processor(sample_rate) {
                Ok(tp) => tp,
                Err(crate::cosyvoice3::CosyVoice3HttpError::BadRequest(err)) => {
                    return api_error(StatusCode::BAD_REQUEST, "invalid_speed", err);
                }
                Err(crate::cosyvoice3::CosyVoice3HttpError::Internal(err)) => {
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err);
                }
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let stream_rx = match handle.synthesize_stream(cv3_req, Arc::clone(&cancel)).await {
                Ok(rx) => rx,
                Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err),
            };
            let cancel_guard = CancelOnDrop(cancel);
            let byte_stream = futures_util::stream::unfold(
                (
                    stream_rx,
                    Some(lease),
                    cancel_guard,
                    Some(time_pitch_proc),
                    false,
                ),
                |(mut rx, lease_guard, cancel_guard, mut tp_opt, finished)| async move {
                    if finished {
                        return None;
                    }
                    match rx.recv().await {
                        Some(tensa_cosyvoice3::StreamEvent::Chunk(chunk)) => {
                            let bytes = if let Some(ref mut tp) = tp_opt
                                && !tp.is_passthrough()
                            {
                                match tp.push(&chunk.samples) {
                                    Ok(processed) => f32_pcm_to_s16le(&processed),
                                    Err(err) => {
                                        drop(lease_guard);
                                        return Some((
                                            Err(std::io::Error::other(err.to_string())),
                                            (rx, None, cancel_guard, None, true),
                                        ));
                                    }
                                }
                            } else {
                                f32_pcm_to_s16le(&chunk.samples)
                            };
                            Some((
                                Ok::<_, std::io::Error>(bytes),
                                (rx, lease_guard, cancel_guard, tp_opt, false),
                            ))
                        }
                        Some(tensa_cosyvoice3::StreamEvent::Error(err)) => {
                            drop(lease_guard);
                            Some((
                                Err(std::io::Error::other(err)),
                                (rx, None, cancel_guard, None, true),
                            ))
                        }
                        Some(tensa_cosyvoice3::StreamEvent::Done(_)) | None => {
                            drop(lease_guard);
                            if let Some(mut tp) = tp_opt.take()
                                && !tp.is_passthrough()
                            {
                                match tp.finish() {
                                    Ok(tail) if !tail.is_empty() => {
                                        return Some((
                                            Ok::<_, std::io::Error>(f32_pcm_to_s16le(&tail)),
                                            (rx, None, cancel_guard, None, true),
                                        ));
                                    }
                                    Ok(_) => {}
                                    Err(err) => {
                                        return Some((
                                            Err(std::io::Error::other(err.to_string())),
                                            (rx, None, cancel_guard, None, true),
                                        ));
                                    }
                                }
                            }
                            None
                        }
                        Some(_) => Some((
                            Ok::<_, std::io::Error>(Vec::new()),
                            (rx, lease_guard, cancel_guard, tp_opt, false),
                        )),
                    }
                },
            )
            .boxed();

            let mut resp = Response::new(Body::from_stream(byte_stream));
            if let Ok(ct) = HeaderValue::from_str(&format!(
                "audio/pcm; rate={sample_rate}; channels=1; format=s16le"
            )) {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
                resp.headers_mut().insert("x-audio-sample-rate", sr);
            }
            return resp;
        }

        let format = req.response_format.trim().to_ascii_lowercase();
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
        let outcome = match crate::cosyvoice3::synthesize_cosyvoice3(
            &handle, cv3_req, &format, time_pitch, cancel,
        )
        .await
        {
            Ok(out) => out,
            Err(crate::cosyvoice3::CosyVoice3HttpError::BadRequest(err)) => {
                return api_error(StatusCode::BAD_REQUEST, "tts_failed", err);
            }
            Err(crate::cosyvoice3::CosyVoice3HttpError::Internal(err)) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err);
            }
        };
        let peak_mb = loaded_cv3.memory_bytes() / (1024 * 1024);
        drop(lease);

        let artifact_id = if outcome.ext == "wav" && req.save_artifact.unwrap_or(true) {
            let preview: String = text.chars().take(120).collect();
            let meta_json = serde_json::json!({
                "engine": "cosyvoice3",
                "voice": req.voice,
                "instruct": instruct,
                "speed": req.speed,
                "pitchSemitones": req.pitch_semitones,
                "sampleRate": outcome.sample_rate,
                "durationMs": outcome.duration_ms,
                "elapsedMs": outcome.elapsed_ms,
                "rtf": outcome.rtf,
                "speechTokens": outcome.speech_tokens,
            });
            state
                .artifacts
                .put_bytes_with_metadata(
                    ModelCapability::Tts,
                    &model_id,
                    outcome.content_type,
                    outcome.ext,
                    &preview,
                    &outcome.payload,
                    Some(meta_json),
                )
                .await
                .ok()
                .map(|meta| meta.id)
        } else {
            None
        };

        let mut resp = (
            [(header::CONTENT_TYPE, outcome.content_type)],
            outcome.payload,
        )
            .into_response();
        if let Ok(sr) = HeaderValue::from_str(&outcome.sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        if let Ok(dur) = HeaderValue::from_str(&outcome.duration_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-duration-ms", dur);
        }
        if let Ok(elapsed) = HeaderValue::from_str(&outcome.elapsed_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
        }
        if let Ok(rtf) = HeaderValue::from_str(&format!("{:.3}", outcome.rtf)) {
            resp.headers_mut().insert("x-cosyvoice3-rtf", rtf);
        }
        #[allow(clippy::cast_precision_loss)]
        if let Ok(dur_s) =
            HeaderValue::from_str(&format!("{:.2}", outcome.duration_ms as f64 / 1000.0))
        {
            resp.headers_mut()
                .insert("x-cosyvoice3-duration-secs", dur_s);
        }
        if let Ok(toks) = HeaderValue::from_str(&outcome.speech_tokens.to_string()) {
            resp.headers_mut().insert("x-cosyvoice3-tokens", toks);
        }
        if peak_mb > 0
            && let Ok(peak) = HeaderValue::from_str(&peak_mb.to_string())
        {
            resp.headers_mut()
                .insert("x-cosyvoice3-peak-memory-mb", peak);
        }
        if let Some(id) = artifact_id
            && let Ok(val) = HeaderValue::from_str(&id)
        {
            resp.headers_mut().insert("x-tensa-artifact-id", val);
        }
        return resp;
    }

    let _ = emo_wav;
    if !(0.5..=2.0).contains(&req.speed) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_speed",
            "`speed` must be in 0.5..=2.0 for VoxCPM2",
        );
    }
    let Some(loaded_vox) = lease.downcast_ref::<LoadedVoxCpm>() else {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "wrong_model_type",
            format!("model `{model_id}` is not a supported TTS engine"),
        );
    };
    let handle = loaded_vox.handle();

    let mut resolved_instruct = req
        .instruct
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let trim_vad = req.trim_silence_vad.unwrap_or(true);
    let mut voice_prompt = match VoicePrompt::from_wav_bytes(
        ref_wav.as_deref(),
        prompt_wav.as_deref(),
        req.prompt_text.clone(),
        trim_vad,
    ) {
        Ok(vp) => vp,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_audio",
                err.to_string(),
            );
        }
    };

    // Apply explicit `preset` (merging with additional `instruct` when both are provided).
    if let Some(preset_id) = req
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && let Some(preset) = find_preset(preset_id)
    {
        resolved_instruct = match resolved_instruct {
            Some(extra) if !extra.eq_ignore_ascii_case(preset.instruct) => {
                Some(format!("{}, {extra}", preset.instruct))
            }
            _ => Some(preset.instruct.to_owned()),
        };
    }

    // Resolve named voice (built-in preset or saved VoiceStore profile) when no inline WAV was
    // supplied.
    if voice_prompt.is_none()
        && let Some(voice_id) = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
    {
        if let Some(preset) = find_preset(voice_id) {
            resolved_instruct = match resolved_instruct {
                Some(extra) if !extra.eq_ignore_ascii_case(preset.instruct) => {
                    Some(format!("{}, {extra}", preset.instruct))
                }
                _ => Some(preset.instruct.to_owned()),
            };
        } else if let Ok(vname) = VoiceName::parse(voice_id)
            && let Ok(Ok(Ok((vp, default_inst)))) = tokio::task::spawn_blocking(move || {
                VoiceStore::open(VoiceStore::default_dir())
                    .map(|store| store.load_for_synthesis(&vname))
            })
            .await
        {
            voice_prompt = vp;
            if resolved_instruct.is_none() {
                resolved_instruct = default_inst;
            }
        }
    }

    let mut synth = SynthesisRequest::builder()
        .text(text.to_owned())
        .speed(req.speed)
        .preserve_pitch(req.preserve_pitch)
        .pitch_semitones(req.pitch_semitones)
        .cfg_value(req.cfg_value.unwrap_or(2.0).clamp(0.5, 6.0))
        .inference_timesteps(req.inference_timesteps.unwrap_or(10).clamp(1, 50))
        .use_cfg_zero_star(req.use_cfg_zero_star.unwrap_or(true))
        .temperature(req.temperature.unwrap_or(1.0).clamp(0.1, 2.0))
        .max_tokens(req.max_tokens.unwrap_or(2000).clamp(10, 8192))
        .auto_chunk(req.auto_chunk.unwrap_or(true))
        .chunk_max_units(req.chunk_max_units.unwrap_or(180).clamp(40, 1000))
        .stream_chunk_patches(req.stream_chunk_patches.unwrap_or(2).clamp(1, 8))
        .normalize_text(req.normalize_text.unwrap_or(true))
        .retry_badcase(req.retry_badcase.unwrap_or(true))
        .build();
    synth.instruct = resolved_instruct.clone();
    synth.voice_prompt = voice_prompt;
    synth.seed = req.seed;

    let sample_rate = handle.sample_rate();

    if req.stream {
        let stream_rx = match handle.synthesize_stream(synth).await {
            Ok(rx) => rx,
            Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err),
        };
        let byte_stream = futures_util::stream::unfold(
            (stream_rx, Some(lease)),
            |(mut rx, lease_guard)| async move {
                match rx.recv().await {
                    Some(StreamEvent::Chunk(chunk)) => {
                        let bytes = f32_pcm_to_s16le(&chunk.samples);
                        Some((Ok::<_, std::io::Error>(bytes), (rx, lease_guard)))
                    }
                    Some(StreamEvent::Error(err)) => {
                        drop(lease_guard);
                        Some((Err(std::io::Error::other(err.to_string())), (rx, None)))
                    }
                    Some(StreamEvent::Done(_)) | None => {
                        drop(lease_guard);
                        None
                    }
                }
            },
        )
        .boxed();

        let mut resp = Response::new(Body::from_stream(byte_stream));
        if let Ok(ct) = HeaderValue::from_str(&format!(
            "audio/pcm; rate={sample_rate}; channels=1; format=s16le"
        )) {
            resp.headers_mut().insert(header::CONTENT_TYPE, ct);
        }
        if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        return resp;
    }

    let (samples, stats) = match handle.synthesize(synth).await {
        Ok(res) => res,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err),
    };
    drop(lease);

    let format = req.response_format.trim().to_ascii_lowercase();
    let (content_type, payload, ext) = if format == "pcm" {
        ("audio/pcm", f32_pcm_to_s16le(&samples), "pcm")
    } else {
        match encode_wav_pcm16_bytes(&samples, sample_rate) {
            Ok(wav) => ("audio/wav", wav, "wav"),
            Err(err) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "wav_encode_failed",
                    err.to_string(),
                );
            }
        }
    };

    let artifact_id = if ext == "wav" && req.save_artifact.unwrap_or(true) {
        let preview: String = text.chars().take(120).collect();
        let meta_json = serde_json::json!({
            "engine": "voxcpm2",
            "voice": req.voice.or(req.preset),
            "instruct": resolved_instruct,
            "speed": req.speed,
            "pitchSemitones": req.pitch_semitones,
            "preservePitch": req.preserve_pitch,
            "sampleRate": sample_rate,
            "durationSecs": stats.audio_duration_secs,
            "rtf": stats.rtf,
            "ttfaMs": stats.ttfa.as_millis(),
            "elapsedMs": stats.elapsed.as_millis(),
            "patches": stats.audio_patches,
            "tokens": stats.text_tokens,
            "promptCacheHit": stats.prompt_cache_hit,
        });
        state
            .artifacts
            .put_bytes_with_metadata(
                ModelCapability::Tts,
                handle.model_id(),
                content_type,
                ext,
                &preview,
                &payload,
                Some(meta_json),
            )
            .await
            .ok()
            .map(|meta| meta.id)
    } else {
        None
    };

    let mut resp = ([(header::CONTENT_TYPE, content_type)], payload).into_response();
    if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
        resp.headers_mut().insert("x-audio-sample-rate", sr);
    }
    if let Ok(dur) = HeaderValue::from_str(&format!("{:.0}", stats.audio_duration_secs * 1000.0)) {
        resp.headers_mut().insert("x-tensa-duration-ms", dur);
    }
    if let Ok(elapsed) = HeaderValue::from_str(&stats.elapsed.as_millis().to_string()) {
        resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
    }
    if let Ok(rtf) = HeaderValue::from_str(&format!("{:.3}", stats.rtf)) {
        resp.headers_mut().insert("x-voxcpm-rtf", rtf);
    }
    if let Ok(ttfa) = HeaderValue::from_str(&stats.ttfa.as_millis().to_string()) {
        resp.headers_mut().insert("x-voxcpm-ttfa-ms", ttfa);
    }
    if let Ok(dur_s) = HeaderValue::from_str(&format!("{:.2}", stats.audio_duration_secs)) {
        resp.headers_mut().insert("x-voxcpm-duration-secs", dur_s);
    }
    if let Ok(peak) = HeaderValue::from_str(&format!(
        "{:.1}",
        stats.peak_memory_bytes as f64 / (1024.0 * 1024.0)
    )) {
        resp.headers_mut().insert("x-voxcpm-peak-memory-mb", peak);
    }
    if let Ok(patches) = HeaderValue::from_str(&stats.audio_patches.to_string()) {
        resp.headers_mut().insert("x-voxcpm-patches", patches);
    }
    if let Ok(tokens) = HeaderValue::from_str(&stats.text_tokens.to_string()) {
        resp.headers_mut().insert("x-voxcpm-tokens", tokens);
    }
    if let Ok(hit) = HeaderValue::from_str(if stats.prompt_cache_hit {
        "true"
    } else {
        "false"
    }) {
        resp.headers_mut().insert("x-voxcpm-prompt-cache-hit", hit);
    }
    if let Some(id) = artifact_id
        && let Ok(val) = HeaderValue::from_str(&id)
    {
        resp.headers_mut().insert("x-tensa-artifact-id", val);
    }
    resp
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChunkPreviewRequest {
    text: String,
    #[serde(default, alias = "chunk_max_units")]
    chunk_max_units: Option<usize>,
}

/// `POST /v1/audio/chunk-preview` — previews VoxCPM2 punctuation-aware long-text chunking.
async fn handle_chunk_preview(Json(req): Json<ChunkPreviewRequest>) -> impl IntoResponse {
    let max_units = req.chunk_max_units.unwrap_or(180).clamp(40, 1000);
    let chunks = chunk_text(req.text.trim(), max_units);
    Json(serde_json::json!({ "chunks": chunks, "chunkMaxUnits": max_units }))
}

/// `GET /v1/audio/voices/{name}` — inspect one saved cloned voice profile.
async fn handle_get_voice(AxumPath(raw_name): AxumPath<String>) -> Response {
    let name = match VoiceName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    match tokio::task::spawn_blocking(move || {
        VoiceStore::open(VoiceStore::default_dir())
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "voice_store_error",
                    e.to_string(),
                )
            })
            .and_then(|store| {
                store
                    .get(&name)
                    .map_err(|e| (StatusCode::NOT_FOUND, "voice_not_found", e.to_string()))
            })
    })
    .await
    {
        Ok(Ok(meta)) => Json(meta).into_response(),
        Ok(Err((status, code, msg))) => api_error(status, code, msg),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `GET /v1/audio/voices/{name}/audio/{kind}` — stream saved `ref` or `prompt` WAV for preview.
async fn handle_get_voice_audio(
    AxumPath((raw_name, raw_kind)): AxumPath<(String, String)>,
) -> Response {
    let name = match VoiceName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    let kind = match raw_kind.trim().to_ascii_lowercase().as_str() {
        "ref" | "reference" => VoiceAudioKind::Reference,
        "prompt" => VoiceAudioKind::Prompt,
        _ => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_audio_kind",
                "audio kind must be `ref` or `prompt`",
            );
        }
    };
    match tokio::task::spawn_blocking(move || {
        VoiceStore::open(VoiceStore::default_dir())
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "voice_store_error",
                    e.to_string(),
                )
            })
            .and_then(|store| {
                store.read_audio_bytes(&name, kind).map_err(|e| {
                    (
                        StatusCode::NOT_FOUND,
                        "voice_audio_not_found",
                        e.to_string(),
                    )
                })
            })
    })
    .await
    {
        Ok(Ok(bytes)) => ([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
        Ok(Err((status, code, msg))) => api_error(status, code, msg),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}

// ---------------------------------------------------------------------------
// VoxCPM2 LoRA Recording Studio Dataset endpoints (`/v1/audio/datasets*`)
// ---------------------------------------------------------------------------

fn open_dataset_store_sync() -> Result<DatasetStore, (StatusCode, &'static str, String)> {
    DatasetStore::open(DatasetStore::default_dir()).map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "dataset_store_error",
            err.to_string(),
        )
    })
}

async fn run_dataset_blocking<T, F>(f: F) -> Result<T, Response>
where
    T: Send + 'static,
    F: FnOnce(DatasetStore) -> Result<T, (StatusCode, &'static str, String)> + Send + 'static,
{
    match tokio::task::spawn_blocking(move || {
        let store = open_dataset_store_sync()?;
        f(store)
    })
    .await
    {
        Ok(Ok(val)) => Ok(val),
        Ok(Err((status, code, msg))) => Err(api_error(status, code, msg)),
        Err(err) => Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "dataset_worker_panicked",
            err.to_string(),
        )),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CreateDatasetRequest {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default = "default_true", alias = "seed_default_prompts")]
    seed_default_prompts: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AddClipsRequest {
    style: String,
    text: String,
    #[serde(default = "default_true", alias = "auto_split")]
    auto_split: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UpdateClipRequest {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    style: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveClipAudioRequest {
    #[serde(alias = "audio_wav_base64", alias = "audioBase64")]
    audio_wav_base64: String,
}

fn parse_recording_style(raw: &str) -> Result<RecordingStyle, Response> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "natural" | "casual" | "daily" => Ok(RecordingStyle::Natural),
        "podcast" => Ok(RecordingStyle::Podcast),
        "energetic" | "expressive" => Ok(RecordingStyle::Energetic),
        "calm" | "gentle" | "warm" => Ok(RecordingStyle::Calm),
        other => Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_recording_style",
            format!(
                "unsupported recording style `{other}` (expected natural|podcast|energetic|calm)"
            ),
        )),
    }
}

async fn handle_list_datasets() -> Response {
    match run_dataset_blocking(|store| {
        store.list().map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "dataset_list_failed",
                err.to_string(),
            )
        })
    })
    .await
    {
        Ok(list) => Json(serde_json::json!({ "datasets": list })).into_response(),
        Err(resp) => resp,
    }
}

async fn handle_create_dataset(Json(req): Json<CreateDatasetRequest>) -> Response {
    let name = match DatasetName::parse(&req.name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    let description = req.description;
    let seed_default_prompts = req.seed_default_prompts;
    match run_dataset_blocking(move |store| {
        store
            .create(name, description, seed_default_prompts)
            .map_err(|err| {
                (
                    StatusCode::BAD_REQUEST,
                    "dataset_create_failed",
                    err.to_string(),
                )
            })
    })
    .await
    {
        Ok(record) => (StatusCode::CREATED, Json(record)).into_response(),
        Err(resp) => resp,
    }
}

async fn handle_get_dataset(AxumPath(raw_name): AxumPath<String>) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    match run_dataset_blocking(move |store| {
        store
            .get(&name)
            .map_err(|err| (StatusCode::NOT_FOUND, "dataset_not_found", err.to_string()))
    })
    .await
    {
        Ok(record) => Json(record).into_response(),
        Err(resp) => resp,
    }
}

async fn handle_delete_dataset(AxumPath(raw_name): AxumPath<String>) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    match run_dataset_blocking(move |store| {
        store
            .delete(&name)
            .map_err(|err| (StatusCode::NOT_FOUND, "dataset_not_found", err.to_string()))
    })
    .await
    {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(resp) => resp,
    }
}

async fn handle_add_dataset_clips(
    AxumPath(raw_name): AxumPath<String>,
    Json(req): Json<AddClipsRequest>,
) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    let style = match parse_recording_style(&req.style) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let text = req.text;
    let auto_split = req.auto_split;
    match run_dataset_blocking(move |store| {
        store
            .add_clips(&name, style, &text, auto_split)
            .map_err(|err| (StatusCode::BAD_REQUEST, "add_clips_failed", err.to_string()))
    })
    .await
    {
        Ok(clips) => (
            StatusCode::CREATED,
            Json(serde_json::json!({ "clips": clips })),
        )
            .into_response(),
        Err(resp) => resp,
    }
}

async fn handle_update_dataset_clip(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
    Json(req): Json<UpdateClipRequest>,
) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    let clip_id = match ClipId::parse(&raw_clip) {
        Ok(c) => c,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_clip_id", err.to_string()),
    };
    let style = match req.style.as_deref() {
        Some(s) => match parse_recording_style(s) {
            Ok(parsed) => Some(parsed),
            Err(resp) => return resp,
        },
        None => None,
    };
    let text = req.text;
    match run_dataset_blocking(move |store| {
        store
            .update_clip(&name, &clip_id, text, style)
            .map_err(|err| {
                (
                    StatusCode::BAD_REQUEST,
                    "update_clip_failed",
                    err.to_string(),
                )
            })
    })
    .await
    {
        Ok(clip) => Json(clip).into_response(),
        Err(resp) => resp,
    }
}

async fn handle_delete_dataset_clip(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    let clip_id = match ClipId::parse(&raw_clip) {
        Ok(c) => c,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_clip_id", err.to_string()),
    };
    match run_dataset_blocking(move |store| {
        store
            .delete_clip(&name, &clip_id)
            .map_err(|err| (StatusCode::NOT_FOUND, "clip_not_found", err.to_string()))
    })
    .await
    {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(resp) => resp,
    }
}

async fn handle_get_dataset_clip_audio(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    let clip_id = match ClipId::parse(&raw_clip) {
        Ok(c) => c,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_clip_id", err.to_string()),
    };
    match run_dataset_blocking(move |store| {
        store.read_clip_audio(&name, &clip_id).map_err(|err| {
            (
                StatusCode::NOT_FOUND,
                "clip_audio_not_found",
                err.to_string(),
            )
        })
    })
    .await
    {
        Ok(bytes) => ([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
        Err(resp) => resp,
    }
}

async fn handle_save_dataset_clip_audio(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
    Json(req): Json<SaveClipAudioRequest>,
) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    let clip_id = match ClipId::parse(&raw_clip) {
        Ok(c) => c,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_clip_id", err.to_string()),
    };
    let audio_b64 = req.audio_wav_base64;
    match tokio::task::spawn_blocking(move || {
        let trimmed = audio_b64.trim();
        if trimmed.is_empty() {
            return Err((
                StatusCode::BAD_REQUEST,
                "missing_audio",
                "audioWavBase64 must not be empty".to_owned(),
            ));
        }
        let payload = trimmed
            .split_once(',')
            .map_or(trimmed, |(_, rhs)| rhs.trim());
        let wav_bytes = BASE64.decode(payload).map_err(|_| {
            (
                StatusCode::BAD_REQUEST,
                "invalid_base64",
                "failed to decode base64 audio payload".to_owned(),
            )
        })?;
        let store = open_dataset_store_sync()?;
        store
            .save_clip_audio(&name, &clip_id, &wav_bytes)
            .map_err(|err| {
                (
                    StatusCode::BAD_REQUEST,
                    "save_clip_audio_failed",
                    err.to_string(),
                )
            })
    })
    .await
    {
        Ok(Ok(clip)) => Json(clip).into_response(),
        Ok(Err((status, code, msg))) => api_error(status, code, msg),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "dataset_worker_panicked",
            err.to_string(),
        ),
    }
}

async fn handle_clear_dataset_clip_audio(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    let clip_id = match ClipId::parse(&raw_clip) {
        Ok(c) => c,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_clip_id", err.to_string()),
    };
    match run_dataset_blocking(move |store| {
        store
            .clear_clip_audio(&name, &clip_id)
            .map_err(|err| (StatusCode::NOT_FOUND, "clip_not_found", err.to_string()))
    })
    .await
    {
        Ok(clip) => Json(clip).into_response(),
        Err(resp) => resp,
    }
}

async fn handle_export_dataset(AxumPath(raw_name): AxumPath<String>) -> Response {
    let name = match DatasetName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_dataset_name",
                err.to_string(),
            );
        }
    };
    match run_dataset_blocking(move |store| {
        store.export_voxcpm2(&name).map_err(|err| {
            (
                StatusCode::BAD_REQUEST,
                "dataset_export_failed",
                err.to_string(),
            )
        })
    })
    .await
    {
        Ok(summary) => Json(summary).into_response(),
        Err(resp) => resp,
    }
}

// ---------------------------------------------------------------------------
// IndexTTS-2.5 NDJSON Streaming & DeepSeek Director Annotation endpoints
// ---------------------------------------------------------------------------

#[cfg(feature = "indextts")]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AnnotateRequest {
    input: String,
    #[serde(default)]
    poetry: Option<bool>,
}

/// `POST /v1/audio/annotate` — DeepSeek AI pacing & emotion annotation for IndexTTS-2.5.
#[cfg(feature = "indextts")]
async fn handle_indextts_annotate(
    headers: HeaderMap,
    Json(req): Json<AnnotateRequest>,
) -> Response {
    let api_key = headers
        .get("x-deepseek-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    match crate::indextts::annotate_script(&req.input, req.poetry, api_key).await {
        Ok(script) => Json(serde_json::json!({ "script": script })).into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, "annotate_failed", err),
    }
}

/// `POST /v1/audio/indextts/stream` — NDJSON per-utterance streaming synthesis for IndexTTS-2.5.
#[cfg(feature = "indextts")]
async fn handle_indextts_stream(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let text = req.input.trim().to_owned();
    if text.is_empty() || text.len() > MAX_TEXT_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_input",
            format!("`input` must be non-empty and <= {MAX_TEXT_BYTES} bytes"),
        );
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_speed",
            "`speed` must be in 0.25..=4.0",
        );
    }
    let ref_wav = match decode_optional_audio_b64(req.ref_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let emo_wav = match decode_optional_audio_b64(req.emo_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let (model_id, lease) = match acquire_tts_lease(
        &state,
        &headers,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
    )
    .await
    {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };
    let Some(loaded_itts) = lease.downcast_ref::<crate::indextts::LoadedIndexTts>() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "wrong_model_type",
            format!("model `{model_id}` is not an IndexTTS-2.5 engine"),
        );
    };
    let engine = loaded_itts.engine();
    let (tx, rx) = mpsc::channel::<serde_json::Value>(16);
    let bg_state = state.clone();
    let save_artifact = req.save_artifact.unwrap_or(true);

    tokio::spawn(async move {
        let tx_chunks = tx.clone();
        let res = crate::indextts::synthesize_indextts_stream(
            engine,
            crate::indextts::IndexTtsSynthParams {
                text: &text,
                voice: req.voice.as_deref(),
                ref_wav: ref_wav.as_deref(),
                emo_wav: emo_wav.as_deref(),
                emo_vector: req.emo_vector,
                emo_spec: req.emo.as_deref(),
                emo_alpha: req.emo_alpha,
                speed: req.speed,
                paragraph_pause_ms: req.paragraph_pause_ms,
                sample_rate: req.sample_rate,
                continuity: req.continuity,
                temperature: req.temperature,
                top_k: req.top_k,
                seed: req.seed,
                greedy: req.greedy,
                language: req.language.as_deref(),
                format: "wav",
            },
            tx_chunks,
        )
        .await;
        drop(lease);

        match res {
            Ok((wav_bytes, sample_rate, duration_ms, elapsed_ms)) => {
                let artifact_id = if save_artifact {
                    let preview: String = text.chars().take(120).collect();
                    bg_state
                        .artifacts
                        .put_bytes_with_metadata(
                            ModelCapability::Tts,
                            &model_id,
                            "audio/wav",
                            "wav",
                            &preview,
                            &wav_bytes,
                            Some(serde_json::json!({
                                "engine": "indextts",
                                "voice": req.voice,
                                "language": req.language,
                                "speed": req.speed,
                                "sampleRate": sample_rate,
                                "durationMs": duration_ms,
                                "elapsedMs": elapsed_ms,
                            })),
                        )
                        .await
                        .ok()
                        .map(|m| m.id)
                } else {
                    None
                };
                let _ = tx
                    .send(serde_json::json!({
                        "event": "done",
                        "sampleRate": sample_rate,
                        "durationMs": duration_ms,
                        "elapsedMs": elapsed_ms,
                        "artifactId": artifact_id,
                        "url": artifact_id.as_ref().map(|id| format!("/v1/artifacts/{id}")),
                    }))
                    .await;
            }
            Err(err) => {
                let _ = tx
                    .send(serde_json::json!({
                        "event": "error",
                        "error": err,
                    }))
                    .await;
            }
        }
    });

    let shutdown_rx = state.shutdown.subscribe();
    let ndjson_stream =
        futures_util::stream::unfold((rx, shutdown_rx), |(mut rx, mut shutdown_rx)| async move {
            tokio::select! {
                biased;
                () = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => None,
                item = rx.recv() => item.map(|val| {
                    let mut line = serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_owned());
                    line.push('\n');
                    (Ok::<_, std::io::Error>(line.into_bytes()), (rx, shutdown_rx))
                }),
            }
        })
        .boxed();

    let mut resp = Response::new(Body::from_stream(ndjson_stream));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson; charset=utf-8"),
    );
    resp
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PresetVoiceDto {
    id: &'static str,
    label: &'static str,
    label_zh: &'static str,
    category: &'static str,
    category_zh: &'static str,
    instruct: &'static str,
    sample_text: &'static str,
    sample_text_zh: &'static str,
}

/// `GET /v1/audio/voices` — list built-in presets and saved cloned voice profiles in parallel
/// without blocking Tokio worker threads.
async fn handle_list_voices(State(state): State<TensaServerState>) -> impl IntoResponse {
    let _ = &state;
    let presets: Vec<PresetVoiceDto> = BUILTIN_PRESETS
        .iter()
        .map(|p| PresetVoiceDto {
            id: p.id,
            label: p.label,
            label_zh: p.label_zh,
            category: p.category,
            category_zh: p.category_zh,
            instruct: p.instruct,
            sample_text: p.sample_text,
            sample_text_zh: p.sample_text_zh,
        })
        .collect();
    let saved_fut = tokio::task::spawn_blocking(|| {
        VoiceStore::open(VoiceStore::default_dir())
            .and_then(|store| store.list())
            .unwrap_or_default()
    });
    #[cfg(feature = "indextts")]
    let indextts_fut = crate::indextts::list_indextts_voices();
    #[cfg(not(feature = "indextts"))]
    let indextts_fut = async { Vec::<serde_json::Value>::new() };
    #[cfg(feature = "f5tts")]
    let f5tts_fut = crate::f5tts::list_f5tts_voices(&state);
    #[cfg(not(feature = "f5tts"))]
    let f5tts_fut = async { Vec::<serde_json::Value>::new() };

    let (saved_res, indextts_voices, f5tts_voices) =
        tokio::join!(saved_fut, indextts_fut, f5tts_fut);
    let saved = saved_res.unwrap_or_default();
    Json(serde_json::json!({
        "presets": presets,
        "voices": saved,
        "indexttsVoices": indextts_voices,
        "f5ttsVoices": f5tts_voices,
    }))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveVoiceRequest {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    instruct: Option<String>,
    #[serde(default, alias = "ref_audio_base64")]
    ref_audio_base64: Option<String>,
    #[serde(default, alias = "prompt_audio_base64")]
    prompt_audio_base64: Option<String>,
    #[serde(default, alias = "prompt_text")]
    prompt_text: Option<String>,
    #[serde(default = "default_true", alias = "trim_silence_vad")]
    trim_silence_vad: bool,
}

/// `POST /v1/audio/voices` — save a reusable cloned voice profile into `VoiceStore`.
async fn handle_save_voice(Json(req): Json<SaveVoiceRequest>) -> Response {
    let name = match VoiceName::parse(&req.name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    match tokio::task::spawn_blocking(move || {
        let decode_opt =
            |raw: Option<&str>| -> Result<Option<Vec<u8>>, (StatusCode, &'static str, String)> {
                let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
                    return Ok(None);
                };
                let payload = s.split_once(',').map_or(s, |(_, rhs)| rhs.trim());
                BASE64.decode(payload).map(Some).map_err(|_| {
                    (
                        StatusCode::BAD_REQUEST,
                        "invalid_base64",
                        "failed to decode base64 audio payload".to_owned(),
                    )
                })
            };
        let ref_wav_bytes = decode_opt(req.ref_audio_base64.as_deref())?;
        let prompt_wav_bytes = decode_opt(req.prompt_audio_base64.as_deref())?;
        let store = VoiceStore::open(VoiceStore::default_dir()).map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "voice_store_error",
                err.to_string(),
            )
        })?;
        let name_str = name.as_str().to_owned();
        let meta = store
            .save(SaveVoiceInput {
                name,
                description: req.description,
                instruct: req.instruct,
                ref_wav_bytes,
                prompt_wav_bytes,
                prompt_text: req.prompt_text,
                trim_silence_vad: req.trim_silence_vad,
            })
            .map_err(|err| {
                (
                    StatusCode::BAD_REQUEST,
                    "voice_save_failed",
                    err.to_string(),
                )
            })?;
        #[cfg(feature = "cosyvoice3")]
        {
            let cv3_file =
                crate::cosyvoice3::default_voices_dir().join(format!("{name_str}.cv3_voice"));
            if cv3_file.is_file() {
                #[allow(clippy::disallowed_methods)]
                let _ = std::fs::remove_file(cv3_file);
            }
        }
        Ok(meta)
    })
    .await
    {
        Ok(Ok(meta)) => (StatusCode::CREATED, Json(meta)).into_response(),
        Ok(Err((status, code, msg))) => api_error(status, code, msg),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `DELETE /v1/audio/voices/{name}` — delete a saved voice profile.
async fn handle_delete_voice(AxumPath(raw_name): AxumPath<String>) -> Response {
    let name = match VoiceName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    let name_str = name.as_str().to_owned();
    match tokio::task::spawn_blocking(move || {
        let store = VoiceStore::open(VoiceStore::default_dir()).map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "voice_store_error",
                err.to_string(),
            )
        })?;
        store
            .delete(&name)
            .map_err(|err| (StatusCode::NOT_FOUND, "voice_not_found", err.to_string()))?;
        #[cfg(feature = "cosyvoice3")]
        {
            let cv3_file = crate::cosyvoice3::default_voices_dir()
                .join(format!("{}.cv3_voice", name.as_str()));
            if cv3_file.is_file() {
                #[allow(clippy::disallowed_methods)]
                let _ = std::fs::remove_file(cv3_file);
            }
        }
        Ok(())
    })
    .await
    {
        Ok(Ok(())) => {
            Json(serde_json::json!({ "deleted": true, "name": name_str })).into_response()
        }
        Ok(Err((status, code, msg))) => api_error(status, code, msg),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}
