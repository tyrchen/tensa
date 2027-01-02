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
    http::HeaderMap,
    response::Response,
    routing::{get, post, put},
};
#[cfg(feature = "indextts")]
use futures_util::StreamExt as _;
use serde::Deserialize;
use tensa_runtime::{AcquireOptions, ModelCapability};
use tensa_server::{
    TensaServerState,
    routes::{error_response, parse_keep_alive_header},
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
use crate::media_common::decode_optional_base64_capped;
#[cfg(feature = "indextts")]
use crate::media_common::{bad_request, save_tts_artifact};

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

async fn acquire_tts_lease(
    state: &TensaServerState,
    headers: &HeaderMap,
    requested_model: Option<&str>,
) -> Result<(String, tensa_runtime::ModelLease), Response> {
    let model_id = tensa_server::routes::resolve_model_for_capability(
        state,
        requested_model,
        ModelCapability::Tts,
        "tts_model_unavailable",
        "no TTS model is registered on this tensa daemon; run `tensa pull voxcpm` and restart \
         `tensa serve`",
    )?;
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
#[allow(dead_code)] // optional engine-specific fields depend on compiled TTS feature flags
struct SpeechRequest {
    #[serde(default)]
    pub(super) model: Option<String>,
    #[serde(alias = "text")]
    pub(super) input: String,
    #[serde(default)]
    pub(super) voice: Option<String>,
    #[serde(default)]
    pub(super) preset: Option<String>,
    #[serde(default = "default_wav", alias = "response_format")]
    pub(super) response_format: String,
    #[serde(default = "default_speed")]
    pub(super) speed: f32,
    #[serde(default, alias = "pitch_semitones")]
    pub(super) pitch_semitones: f32,
    #[serde(default = "default_true", alias = "preserve_pitch")]
    pub(super) preserve_pitch: bool,
    #[serde(default)]
    pub(super) instruct: Option<String>,
    #[serde(default, alias = "cfg_value", alias = "cfg")]
    pub(super) cfg_value: Option<f32>,
    #[serde(default, alias = "inference_timesteps", alias = "steps")]
    pub(super) inference_timesteps: Option<usize>,
    #[serde(default, alias = "use_cfg_zero_star")]
    pub(super) use_cfg_zero_star: Option<bool>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default, alias = "max_tokens")]
    pub(super) max_tokens: Option<usize>,
    #[serde(default, alias = "auto_chunk")]
    pub(super) auto_chunk: Option<bool>,
    #[serde(default, alias = "chunk_max_units")]
    pub(super) chunk_max_units: Option<usize>,
    #[serde(default, alias = "stream_chunk_patches")]
    pub(super) stream_chunk_patches: Option<usize>,
    #[serde(default, alias = "normalize_text")]
    pub(super) normalize_text: Option<bool>,
    #[serde(default, alias = "retry_badcase")]
    pub(super) retry_badcase: Option<bool>,
    #[serde(default, alias = "trim_silence_vad")]
    pub(super) trim_silence_vad: Option<bool>,
    #[serde(default, alias = "ref_audio_base64", alias = "refAudioWavBase64")]
    pub(super) ref_audio_base64: Option<String>,
    #[serde(default, alias = "prompt_audio_base64", alias = "promptAudioWavBase64")]
    pub(super) prompt_audio_base64: Option<String>,
    #[serde(default, alias = "prompt_text")]
    pub(super) prompt_text: Option<String>,
    #[serde(default)]
    pub(super) stream: bool,
    #[serde(default, alias = "save_artifact")]
    pub(super) save_artifact: Option<bool>,
    #[serde(default, alias = "emo_vec", alias = "emo_vector")]
    pub(super) emo_vector: Option<[f32; 8]>,
    #[serde(default)]
    pub(super) emo: Option<String>,
    #[serde(default, alias = "emo_alpha")]
    pub(super) emo_alpha: Option<f32>,
    #[serde(default, alias = "emo_audio_base64")]
    pub(super) emo_audio_base64: Option<String>,
    #[serde(default, alias = "paragraph_pause_ms")]
    pub(super) paragraph_pause_ms: Option<u32>,
    #[serde(default, alias = "sample_rate")]
    pub(super) sample_rate: Option<u32>,
    #[serde(default)]
    pub(super) continuity: bool,
    #[serde(default)]
    pub(super) greedy: bool,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default, alias = "top_k")]
    pub(super) top_k: Option<u32>,
    #[serde(default, alias = "lang")]
    pub(super) language: Option<String>,
    #[serde(default, alias = "ref_text")]
    pub(super) ref_text: Option<String>,
    #[serde(default)]
    pub(super) sway: Option<f32>,
    #[serde(default, alias = "use_epss", alias = "epss")]
    pub(super) use_epss: Option<bool>,
    #[serde(default, alias = "cfg_skip_tail")]
    pub(super) cfg_skip_tail: Option<usize>,
    #[serde(default, alias = "tea_cache_thresh")]
    pub(super) tea_cache_thresh: Option<f32>,
}

#[cfg(feature = "indextts")]
impl SpeechRequest {
    pub(super) fn to_indextts_params<'a>(
        &'a self,
        text: &'a str,
        ref_wav: Option<&'a [u8]>,
        emo_wav: Option<&'a [u8]>,
        format: &'a str,
    ) -> crate::indextts::IndexTtsSynthParams<'a> {
        crate::indextts::IndexTtsSynthParams {
            text,
            voice: self.voice.as_deref(),
            ref_wav,
            emo_wav,
            emo_vector: self.emo_vector,
            emo_spec: self.emo.as_deref(),
            emo_alpha: self.emo_alpha,
            speed: self.speed,
            paragraph_pause_ms: self.paragraph_pause_ms,
            sample_rate: self.sample_rate,
            continuity: self.continuity,
            temperature: self.temperature,
            top_k: self.top_k,
            seed: self.seed,
            greedy: self.greedy,
            language: self.language.as_deref(),
            format,
        }
    }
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
    decode_optional_base64_capped(raw, Some(MAX_VOICE_PROMPT_BYTES), "voice prompt audio")
}

#[cfg(feature = "indextts")]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AnnotateRequest {
    input: String,
    #[serde(default)]
    poetry: Option<bool>,
}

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
        Err(err) => bad_request("annotate_failed", err),
    }
}

#[cfg(feature = "indextts")]
async fn handle_indextts_stream(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, Response> {
    let text = req.input.trim().to_owned();
    if text.is_empty() || text.len() > MAX_TEXT_BYTES {
        return Err(bad_request(
            "invalid_input",
            format!("`input` must be non-empty and <= {MAX_TEXT_BYTES} bytes"),
        ));
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return Err(bad_request(
            "invalid_speed",
            "`speed` must be in 0.25..=4.0",
        ));
    }
    let ref_wav = decode_optional_audio_b64(req.ref_audio_base64.as_deref())?;
    let emo_wav = decode_optional_audio_b64(req.emo_audio_base64.as_deref())?;
    let (model_id, lease) = acquire_tts_lease(
        &state,
        &headers,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
    )
    .await?;
    let Some(loaded_itts) = lease.downcast_ref::<crate::indextts::LoadedIndexTts>() else {
        return Err(bad_request(
            "wrong_model_type",
            format!("model `{model_id}` is not an IndexTTS-2.5 engine"),
        ));
    };
    let engine = loaded_itts.engine();
    let (tx, rx) = mpsc::channel::<serde_json::Value>(16);
    let bg_state = state.clone();
    let save_artifact = req.save_artifact.unwrap_or(true);

    tokio::spawn(async move {
        let params = req.to_indextts_params(&text, ref_wav.as_deref(), emo_wav.as_deref(), "wav");
        let res = crate::indextts::synthesize_indextts_stream(engine, params, tx.clone()).await;
        drop(lease);

        let evt = match res {
            Ok((wav_bytes, sample_rate, duration_ms, elapsed_ms)) => {
                let artifact_id = if save_artifact {
                    save_tts_artifact(
                        &bg_state,
                        &model_id,
                        &text,
                        "audio/wav",
                        "wav",
                        &wav_bytes,
                        serde_json::json!({
                            "engine": "indextts",
                            "voice": req.voice,
                            "language": req.language,
                            "speed": req.speed,
                            "sampleRate": sample_rate,
                            "durationMs": duration_ms,
                            "elapsedMs": elapsed_ms,
                        }),
                    )
                    .await
                } else {
                    None
                };
                serde_json::json!({
                    "event": "done",
                    "sampleRate": sample_rate,
                    "durationMs": duration_ms,
                    "elapsedMs": elapsed_ms,
                    "artifactId": artifact_id,
                    "url": artifact_id.as_ref().map(|id| format!("/v1/artifacts/{id}")),
                })
            }
            Err(err) => serde_json::json!({ "event": "error", "error": err }),
        };
        let _ = tx.send(evt).await;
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
    Ok(resp)
}
