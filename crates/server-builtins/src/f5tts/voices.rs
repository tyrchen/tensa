//! HTTP CRUD routes and voice store resolution for `/v1/audio/f5tts/voices`.

use std::path::PathBuf;

use axum::{
    Json,
    extract::{Path as AxumPath, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::Deserialize;
use tensa_f5_tts::{
    F5VoiceMeta, F5VoiceName, F5VoiceStore, MAX_LORA_BYTES, MAX_REF_WAV_BYTES, SaveF5VoiceInput,
};
use tensa_server::{TensaServerState, routes::api_error};

/// Configured F5-TTS voice profile library directory stored in [`TensaServerState`] extensions so
/// both synthesis and `/v1/audio/f5tts/voices` routes share the exact same store root.
#[derive(Debug, Clone)]
pub struct F5VoiceStoreConfig(pub PathBuf);

fn resolve_voices_dir(state: &TensaServerState) -> PathBuf {
    state
        .extension::<F5VoiceStoreConfig>()
        .map_or_else(F5VoiceStore::default_dir, |cfg| cfg.0.clone())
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
    let voices = list_f5tts_voices(&state).await;
    Json(serde_json::json!({ "voices": voices }))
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

fn decode_b64_capped(raw: &str, max_bytes: usize, label: &str) -> Result<Vec<u8>, Response> {
    let trimmed = raw.trim();
    let payload = trimmed
        .split_once(',')
        .map_or(trimmed, |(_, rhs)| rhs.trim());
    let max_b64_len = max_bytes.saturating_mul(4).div_ceil(3).saturating_add(16);
    if payload.len() > max_b64_len {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("{label} exceeds maximum size ({max_bytes} bytes)"),
        ));
    }
    let bytes = BASE64.decode(payload).map_err(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_base64",
            format!("{label} is not valid base64"),
        )
    })?;
    if bytes.len() > max_bytes {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("{label} exceeds maximum size ({max_bytes} bytes)"),
        ));
    }
    Ok(bytes)
}

/// `POST /v1/audio/f5tts/voices` — save a reusable F5-TTS voice profile (reference WAV +
/// transcript + optional LoRA `.safetensors` adapter).
pub async fn handle_save_f5tts_voice(
    State(state): State<TensaServerState>,
    Json(req): Json<SaveF5VoiceRequest>,
) -> Response {
    save_f5tts_voice_in_dir(resolve_voices_dir(&state), req).await
}

pub(super) async fn save_f5tts_voice_in_dir(root: PathBuf, req: SaveF5VoiceRequest) -> Response {
    let name = match F5VoiceName::parse(&req.name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    let ref_wav_bytes =
        match decode_b64_capped(&req.ref_audio_base64, MAX_REF_WAV_BYTES, "refAudioBase64") {
            Ok(b) => b,
            Err(resp) => return resp,
        };
    let lora_bytes = match req
        .lora_base64
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => match decode_b64_capped(raw, MAX_LORA_BYTES, "loraBase64") {
            Ok(b) => Some(b),
            Err(resp) => return resp,
        },
        None => None,
    };

    match tokio::task::spawn_blocking(move || {
        let store = F5VoiceStore::open(root)?;
        store.save(SaveF5VoiceInput {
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
    })
    .await
    {
        Ok(Ok(meta)) => (StatusCode::CREATED, Json(meta)).into_response(),
        Ok(Err(err)) => api_error(
            StatusCode::BAD_REQUEST,
            "f5tts_voice_save_failed",
            err.to_string(),
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `GET /v1/audio/f5tts/voices/{name}/audio` — stream the saved 24 kHz reference WAV for preview.
pub async fn handle_get_f5tts_voice_audio(
    State(state): State<TensaServerState>,
    AxumPath(raw_name): AxumPath<String>,
) -> Response {
    get_f5tts_voice_audio_in_dir(resolve_voices_dir(&state), raw_name).await
}

pub(super) async fn get_f5tts_voice_audio_in_dir(root: PathBuf, raw_name: String) -> Response {
    let name = match F5VoiceName::parse(&raw_name) {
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
        let store = F5VoiceStore::open(root)?;
        store.read_ref_wav(&name)
    })
    .await
    {
        Ok(Ok(wav)) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Ok(Err(err)) => api_error(StatusCode::NOT_FOUND, "voice_not_found", err.to_string()),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `DELETE /v1/audio/f5tts/voices/{name}` — atomically delete an F5-TTS voice profile and its
/// LoRA weights.
pub async fn handle_delete_f5tts_voice(
    State(state): State<TensaServerState>,
    AxumPath(raw_name): AxumPath<String>,
) -> Response {
    delete_f5tts_voice_in_dir(resolve_voices_dir(&state), raw_name).await
}

pub(super) async fn delete_f5tts_voice_in_dir(root: PathBuf, raw_name: String) -> Response {
    let name = match F5VoiceName::parse(&raw_name) {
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
        let store = F5VoiceStore::open(root)?;
        store.delete(&name)
    })
    .await
    {
        Ok(Ok(())) => {
            Json(serde_json::json!({ "deleted": true, "name": name_str })).into_response()
        }
        Ok(Err(err)) => api_error(StatusCode::NOT_FOUND, "voice_not_found", err.to_string()),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_worker_panicked",
            err.to_string(),
        ),
    }
}
