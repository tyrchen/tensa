//! HTTP CRUD routes and voice store resolution for `/v1/audio/f5tts/voices`.

use std::path::PathBuf;

use axum::{
    Json,
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use tensa_f5_tts::{
    F5VoiceMeta, F5VoiceName, F5VoiceStore, MAX_LORA_BYTES, MAX_REF_WAV_BYTES, SaveF5VoiceInput,
};
use tensa_server::TensaServerState;

use crate::media_common::{
    bad_request, decode_base64_capped, decode_optional_base64_capped, map_api_err,
    run_blocking_api, wav_response,
};

/// Configured F5-TTS voice profile library directory stored in [`TensaServerState`] extensions so
/// both synthesis and `/v1/audio/f5tts/voices` routes share the exact same store root.
#[derive(Debug, Clone)]
pub struct F5VoiceStoreConfig(pub PathBuf);

fn resolve_voices_dir(state: &TensaServerState) -> PathBuf {
    state
        .extension::<F5VoiceStoreConfig>()
        .map_or_else(F5VoiceStore::default_dir, |cfg| cfg.0.clone())
}

fn parse_f5_voice_name(raw: &str) -> Result<F5VoiceName, Response> {
    F5VoiceName::parse(raw).map_err(|e| bad_request("invalid_voice_name", e.to_string()))
}

/// Lists saved F5-TTS voice profiles from the configured store without blocking Tokio workers.
pub async fn list_f5tts_voices(state: &TensaServerState) -> Vec<F5VoiceMeta> {
    let root = resolve_voices_dir(state);
    tokio::task::spawn_blocking(move || {
        F5VoiceStore::open(root)
            .and_then(|s| s.list())
            .unwrap_or_default()
    })
    .await
    .unwrap_or_default()
}

/// `GET /v1/audio/f5tts/voices` — list saved F5-TTS voice profiles.
pub async fn handle_list_f5tts_voices(State(state): State<TensaServerState>) -> impl IntoResponse {
    Json(serde_json::json!({ "voices": list_f5tts_voices(&state).await }))
}

/// JSON request payload for `POST /v1/audio/f5tts/voices`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveF5VoiceRequest {
    pub(super) name: String,
    #[serde(default)]
    pub(super) description: Option<String>,
    #[serde(alias = "ref_text", alias = "promptText", alias = "prompt_text")]
    pub(super) ref_text: String,
    #[serde(alias = "ref_audio_base64", alias = "refAudioWavBase64")]
    pub(super) ref_audio_base64: String,
    #[serde(default, alias = "lora_base64", alias = "loraSafetensorsBase64")]
    pub(super) lora_base64: Option<String>,
    #[serde(default = "default_lora_rank", alias = "lora_rank")]
    pub(super) lora_rank: usize,
    #[serde(default = "default_lora_alpha", alias = "lora_alpha")]
    pub(super) lora_alpha: f32,
    #[serde(default, alias = "default_steps")]
    pub(super) default_steps: Option<usize>,
    #[serde(default, alias = "default_cfg")]
    pub(super) default_cfg: Option<f32>,
}

const fn default_lora_rank() -> usize {
    16
}
const fn default_lora_alpha() -> f32 {
    32.0
}

/// `POST /v1/audio/f5tts/voices` — save a reusable F5-TTS voice profile.
pub async fn handle_save_f5tts_voice(
    State(state): State<TensaServerState>,
    Json(req): Json<SaveF5VoiceRequest>,
) -> Response {
    save_f5tts_voice_in_dir(resolve_voices_dir(&state), req).await
}

pub(super) async fn save_f5tts_voice_in_dir(root: PathBuf, req: SaveF5VoiceRequest) -> Response {
    async {
        let name = parse_f5_voice_name(&req.name)?;
        let ref_wav_bytes = decode_base64_capped(
            &req.ref_audio_base64,
            Some(MAX_REF_WAV_BYTES),
            "refAudioBase64",
        )?;
        let lora_bytes = decode_optional_base64_capped(
            req.lora_base64.as_deref(),
            Some(MAX_LORA_BYTES),
            "loraBase64",
        )?;
        let meta = run_blocking_api("voice_worker_panicked", move || {
            let store = F5VoiceStore::open(root).map_err(map_api_err(
                StatusCode::BAD_REQUEST,
                "f5tts_voice_save_failed",
            ))?;
            store
                .save(SaveF5VoiceInput {
                    name,
                    description: req.description,
                    ref_text: req.ref_text,
                    ref_wav_bytes,
                    lora_bytes,
                    lora_rank: req.lora_rank,
                    lora_alpha: req.lora_alpha,
                    default_steps: req.default_steps,
                    default_cfg: req.default_cfg,
                })
                .map_err(map_api_err(
                    StatusCode::BAD_REQUEST,
                    "f5tts_voice_save_failed",
                ))
        })
        .await?;
        Ok::<Response, Response>((StatusCode::CREATED, Json(meta)).into_response())
    }
    .await
    .unwrap_or_else(|r| r)
}

/// `GET /v1/audio/f5tts/voices/{name}/audio` — stream the saved 24 kHz reference WAV.
pub async fn handle_get_f5tts_voice_audio(
    State(state): State<TensaServerState>,
    AxumPath(raw_name): AxumPath<String>,
) -> Response {
    get_f5tts_voice_audio_in_dir(resolve_voices_dir(&state), raw_name).await
}

pub(super) async fn get_f5tts_voice_audio_in_dir(root: PathBuf, raw_name: String) -> Response {
    async {
        let name = parse_f5_voice_name(&raw_name)?;
        let wav = run_blocking_api("voice_worker_panicked", move || {
            F5VoiceStore::open(root)
                .and_then(|s| s.read_ref_wav(&name))
                .map_err(map_api_err(StatusCode::NOT_FOUND, "voice_not_found"))
        })
        .await?;
        Ok::<Response, Response>(wav_response(wav))
    }
    .await
    .unwrap_or_else(|r| r)
}

/// `DELETE /v1/audio/f5tts/voices/{name}` — atomically delete an F5-TTS voice profile.
pub async fn handle_delete_f5tts_voice(
    State(state): State<TensaServerState>,
    AxumPath(raw_name): AxumPath<String>,
) -> Response {
    delete_f5tts_voice_in_dir(resolve_voices_dir(&state), raw_name).await
}

pub(super) async fn delete_f5tts_voice_in_dir(root: PathBuf, raw_name: String) -> Response {
    async {
        let name = parse_f5_voice_name(&raw_name)?;
        let name_str = name.as_str().to_owned();
        run_blocking_api("voice_worker_panicked", move || {
            F5VoiceStore::open(root)
                .and_then(|s| s.delete(&name))
                .map_err(map_api_err(StatusCode::NOT_FOUND, "voice_not_found"))
        })
        .await?;
        Ok::<Response, Response>(
            Json(serde_json::json!({ "deleted": true, "name": name_str })).into_response(),
        )
    }
    .await
    .unwrap_or_else(|r| r)
}
