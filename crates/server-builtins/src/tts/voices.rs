//! Saved cloned voice profile CRUD & preview endpoints (`/v1/audio/voices*`).

use axum::{
    Json,
    extract::{Path as AxumPath, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};
use tensa_server::{TensaServerState, routes::api_error};
use tensa_voxcpm::core::{BUILTIN_PRESETS, SaveVoiceInput, VoiceAudioKind, VoiceName, VoiceStore};

use super::default_true;

/// `GET /v1/audio/voices/{name}` — inspect one saved cloned voice profile.
pub(super) async fn handle_get_voice(AxumPath(raw_name): AxumPath<String>) -> Response {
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
pub(super) async fn handle_get_voice_audio(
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
pub(super) async fn handle_list_voices(State(state): State<TensaServerState>) -> impl IntoResponse {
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
pub(super) struct SaveVoiceRequest {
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
pub(super) async fn handle_save_voice(Json(req): Json<SaveVoiceRequest>) -> Response {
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
        #[cfg(not(feature = "cosyvoice3"))]
        let _ = name_str;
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
pub(super) async fn handle_delete_voice(AxumPath(raw_name): AxumPath<String>) -> Response {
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
