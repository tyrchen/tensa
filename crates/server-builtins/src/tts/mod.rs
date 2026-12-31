//! On-demand VoxCPM2 TTS loader and OpenAI-compatible HTTP endpoints (`/v1/audio/speech`,
//! `/v1/audio/voices`) backed by [`tensa_runtime::ModelManager`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

mod actor;
mod datasets;
mod speech;
mod voices;

#[cfg(feature = "indextts")]
use axum::{
    Json,
    body::Body,
    extract::State,
    http::{HeaderValue, header},
    response::IntoResponse,
};
use axum::{
    Router,
    http::{HeaderMap, StatusCode},
    response::Response,
    routing::{get, post, put},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
#[cfg(feature = "indextts")]
use futures_util::StreamExt as _;
use serde::Deserialize;
use tensa_runtime::{AcquireOptions, ModelCapability};
use tensa_server::{
    TensaServerState,
    routes::{api_error, error_response, parse_keep_alive_header},
};
#[cfg(feature = "indextts")]
use tensa_voxcpm::core::model::MAX_TEXT_BYTES;
#[cfg(feature = "indextts")]
use tokio::sync::mpsc;

pub use self::actor::{LoadedVoxCpm, TtsActorHandle, VoxCpmLoader};
use self::{
    datasets::{
        handle_add_dataset_clips, handle_clear_dataset_clip_audio, handle_create_dataset,
        handle_delete_dataset, handle_delete_dataset_clip, handle_export_dataset,
        handle_get_dataset, handle_get_dataset_clip_audio, handle_list_datasets,
        handle_save_dataset_clip_audio, handle_update_dataset_clip,
    },
    speech::{handle_audio_speech, handle_chunk_preview},
    voices::{
        handle_delete_voice, handle_get_voice, handle_get_voice_audio, handle_list_voices,
        handle_save_voice,
    },
};

/// Maximum single base64 voice prompt payload (20 MiB raw audio).
const MAX_VOICE_PROMPT_BYTES: usize = 20 * 1024 * 1024;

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
    pub(super) model: Option<String>,
    /// Text to synthesize (OpenAI `input` or alias `text`).
    #[serde(alias = "text")]
    pub(super) input: String,
    /// Built-in preset ID or saved voice library name.
    #[serde(default)]
    pub(super) voice: Option<String>,
    /// Explicit built-in Voice Design preset ID (optional; merges with `instruct` when both set).
    #[serde(default)]
    pub(super) preset: Option<String>,
    /// Output format: `wav` (default) or `pcm` (48 kHz mono signed 16-bit LE).
    #[serde(default = "default_wav", alias = "response_format")]
    pub(super) response_format: String,
    /// Playback speed multiplier (`0.5..=2.0` for VoxCPM2, `0.25..=4.0` for IndexTTS, default
    /// `1.0`).
    #[serde(default = "default_speed")]
    pub(super) speed: f32,
    /// Pitch shift in semitones (`-6.0..=+6.0`, default `0.0`).
    #[serde(default, alias = "pitch_semitones")]
    pub(super) pitch_semitones: f32,
    /// Preserve pitch when `speed != 1.0` (default `true`).
    #[serde(default = "default_true", alias = "preserve_pitch")]
    pub(super) preserve_pitch: bool,
    /// Optional natural-language style / voice-design instruction.
    #[serde(default)]
    pub(super) instruct: Option<String>,
    /// Optional CFM guidance scale (`0.5..=6.0`, default `2.0`).
    #[serde(default, alias = "cfg_value", alias = "cfg")]
    pub(super) cfg_value: Option<f32>,
    /// Optional CFM ODE steps (`1..=50`, default `10`).
    #[serde(default, alias = "inference_timesteps", alias = "steps")]
    pub(super) inference_timesteps: Option<usize>,
    /// Enable CFG-Zero* projection scaling for VoxCPM2 (default `true`).
    #[serde(default, alias = "use_cfg_zero_star")]
    pub(super) use_cfg_zero_star: Option<bool>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    pub(super) seed: Option<u64>,
    /// Optional max audio patches per chunk for VoxCPM2 (`10..=8192`).
    #[serde(default, alias = "max_tokens")]
    pub(super) max_tokens: Option<usize>,
    /// Enable punctuation auto-chunking for VoxCPM2 (default `true`).
    #[serde(default, alias = "auto_chunk")]
    pub(super) auto_chunk: Option<bool>,
    /// Weighted length threshold per chunk for VoxCPM2 (`40..=1000`, default `180`).
    #[serde(default, alias = "chunk_max_units")]
    pub(super) chunk_max_units: Option<usize>,
    /// Streaming chunk patches for VoxCPM2 (`1..=8`, default `2`).
    #[serde(default, alias = "stream_chunk_patches")]
    pub(super) stream_chunk_patches: Option<usize>,
    /// Normalize Markdown/symbols before VoxCPM2 synthesis (default `true`).
    #[serde(default, alias = "normalize_text")]
    pub(super) normalize_text: Option<bool>,
    /// Retry badcase segments for VoxCPM2 (default `true`).
    #[serde(default, alias = "retry_badcase")]
    pub(super) retry_badcase: Option<bool>,
    /// Trim leading/trailing silence on reference audio via VAD (default `true`).
    #[serde(default, alias = "trim_silence_vad")]
    pub(super) trim_silence_vad: Option<bool>,
    /// Optional base64-encoded WAV reference voice for zero-shot cloning.
    #[serde(default, alias = "ref_audio_base64", alias = "refAudioWavBase64")]
    pub(super) ref_audio_base64: Option<String>,
    /// Optional base64-encoded WAV prompt audio for continuation ("Ultimate Cloning").
    #[serde(default, alias = "prompt_audio_base64", alias = "promptAudioWavBase64")]
    pub(super) prompt_audio_base64: Option<String>,
    /// Verbatim transcript corresponding to `prompt_audio_base64`.
    #[serde(default, alias = "prompt_text")]
    pub(super) prompt_text: Option<String>,
    /// Stream raw 48 kHz mono s16le PCM chunks as they are generated.
    #[serde(default)]
    pub(super) stream: bool,
    /// Save synthesized WAV to `ArtifactStore` history (defaults to `true` for non-streaming WAV).
    #[serde(default, alias = "save_artifact")]
    pub(super) save_artifact: Option<bool>,
    /// Optional 8-class emotion vector for IndexTTS-2.5
    /// (`[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`).
    #[serde(default, alias = "emo_vec", alias = "emo_vector")]
    #[cfg_attr(not(feature = "indextts"), allow(dead_code))]
    pub(super) emo_vector: Option<[f32; 8]>,
    /// Optional compact emotion spec string for IndexTTS-2.5 (e.g.
    /// `"melancholic:0.45,calm:0.25"`).
    #[serde(default)]
    #[cfg_attr(not(feature = "indextts"), allow(dead_code))]
    pub(super) emo: Option<String>,
    /// Optional emotion blending multiplier for IndexTTS-2.5 (`0.0..=2.0`, default `1.0`).
    #[serde(default, alias = "emo_alpha")]
    #[cfg_attr(not(feature = "indextts"), allow(dead_code))]
    pub(super) emo_alpha: Option<f32>,
    /// Optional base64-encoded emotion reference audio for IndexTTS-2.5.
    #[serde(default, alias = "emo_audio_base64")]
    pub(super) emo_audio_base64: Option<String>,
    /// Optional paragraph pause in ms for IndexTTS-2.5 (`0..=5000`, default `600`).
    #[serde(default, alias = "paragraph_pause_ms")]
    #[cfg_attr(not(feature = "indextts"), allow(dead_code))]
    pub(super) paragraph_pause_ms: Option<u32>,
    /// Optional output sample rate for IndexTTS-2.5 (`22050` or `48000`).
    #[serde(default, alias = "sample_rate")]
    #[cfg_attr(not(feature = "indextts"), allow(dead_code))]
    pub(super) sample_rate: Option<u32>,
    /// Optional cross-segment prosody continuity for IndexTTS-2.5.
    #[serde(default)]
    #[cfg_attr(not(feature = "indextts"), allow(dead_code))]
    pub(super) continuity: bool,
    /// Optional greedy decoding toggle for IndexTTS-2.5.
    #[serde(default)]
    #[cfg_attr(not(feature = "indextts"), allow(dead_code))]
    pub(super) greedy: bool,
    /// Optional sampling temperature (`0.05..=2.0`).
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    /// Optional GPT top-k for IndexTTS-2.5 (`0..=8194`, default `3`).
    #[serde(default, alias = "top_k")]
    #[cfg_attr(
        not(any(feature = "indextts", feature = "cosyvoice3")),
        allow(dead_code)
    )]
    pub(super) top_k: Option<u32>,
    /// Optional explicit language hint (`zh`, `en`, `zh/en`, `yue`, `ja`, `es`, `ar`).
    #[serde(default, alias = "lang")]
    #[cfg_attr(not(feature = "indextts"), allow(dead_code))]
    pub(super) language: Option<String>,
    /// Optional verbatim transcript matching `ref_audio_base64` for F5-TTS zero-shot cloning.
    #[serde(default, alias = "ref_text")]
    #[cfg_attr(not(feature = "f5tts"), allow(dead_code))]
    pub(super) ref_text: Option<String>,
    /// Optional Sway sampling coefficient for F5-TTS (default `-1.0`).
    #[serde(default)]
    #[cfg_attr(not(feature = "f5tts"), allow(dead_code))]
    pub(super) sway: Option<f32>,
    /// Enable official F5-TTS EPSS step schedule (default `true`).
    #[serde(default, alias = "use_epss", alias = "epss")]
    #[cfg_attr(not(feature = "f5tts"), allow(dead_code))]
    pub(super) use_epss: Option<bool>,
    /// Number of final F5-TTS ODE steps to skip CFG (`B=1` conditional-only, default `0`).
    #[serde(default, alias = "cfg_skip_tail")]
    #[cfg_attr(not(feature = "f5tts"), allow(dead_code))]
    pub(super) cfg_skip_tail: Option<usize>,
    /// TeaCache relative-L1 skip threshold for F5-TTS (`0.0` disables, typical `0.10..=0.16`).
    #[serde(default, alias = "tea_cache_thresh")]
    #[cfg_attr(not(feature = "f5tts"), allow(dead_code))]
    pub(super) tea_cache_thresh: Option<f32>,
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
