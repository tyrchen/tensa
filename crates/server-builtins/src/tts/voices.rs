//! Saved cloned voice profile CRUD & preview endpoints (`/v1/audio/voices*`).

use axum::{
    Json,
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use tensa_server::TensaServerState;
use tensa_voxcpm::core::{BUILTIN_PRESETS, SaveVoiceInput, VoiceAudioKind, VoiceName, VoiceStore};

use super::default_true;
use crate::media_common::{
    ApiErrorTuple, bad_request, decode_optional_base64_capped, map_api_err, run_blocking_api,
    wav_response,
};

fn parse_voice_name(raw: &str) -> Result<VoiceName, Response> {
    VoiceName::parse(raw).map_err(|e| bad_request("invalid_voice_name", e.to_string()))
}

async fn run_voice_blocking<T, F>(f: F) -> Result<T, Response>
where
    T: Send + 'static,
    F: FnOnce(VoiceStore) -> Result<T, ApiErrorTuple> + Send + 'static,
{
    run_blocking_api("voice_worker_panicked", move || {
        let store = VoiceStore::open(VoiceStore::default_dir()).map_err(map_api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_store_error",
        ))?;
        f(store)
    })
    .await
}

fn invalidate_cosyvoice3_cache(name: &str) {
    #[cfg(feature = "cosyvoice3")]
    {
        let cv3_file = crate::cosyvoice3::default_voices_dir().join(format!("{name}.cv3_voice"));
        if cv3_file.is_file() {
            #[allow(clippy::disallowed_methods)]
            let _ = std::fs::remove_file(cv3_file);
        }
    }
    #[cfg(not(feature = "cosyvoice3"))]
    let _ = name;
}

pub(super) async fn handle_get_voice(
    AxumPath(raw_name): AxumPath<String>,
) -> Result<Response, Response> {
    let name = parse_voice_name(&raw_name)?;
    let meta = run_voice_blocking(move |s| {
        s.get(&name)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "voice_not_found"))
    })
    .await?;
    Ok(Json(meta).into_response())
}

pub(super) async fn handle_get_voice_audio(
    AxumPath((raw_name, raw_kind)): AxumPath<(String, String)>,
) -> Result<Response, Response> {
    let name = parse_voice_name(&raw_name)?;
    let kind = match raw_kind.trim().to_ascii_lowercase().as_str() {
        "ref" | "reference" => VoiceAudioKind::Reference,
        "prompt" => VoiceAudioKind::Prompt,
        _ => {
            return Err(bad_request(
                "invalid_audio_kind",
                "audio kind must be `ref` or `prompt`",
            ));
        }
    };
    let bytes = run_voice_blocking(move |s| {
        s.read_audio_bytes(&name, kind)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "voice_audio_not_found"))
    })
    .await?;
    Ok(wav_response(bytes))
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
    Json(serde_json::json!({
        "presets": presets,
        "voices": saved_res.unwrap_or_default(),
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

pub(super) async fn handle_save_voice(
    Json(req): Json<SaveVoiceRequest>,
) -> Result<Response, Response> {
    let name = parse_voice_name(&req.name)?;
    let ref_wav_bytes =
        decode_optional_base64_capped(req.ref_audio_base64.as_deref(), None, "refAudioBase64")?;
    let prompt_wav_bytes = decode_optional_base64_capped(
        req.prompt_audio_base64.as_deref(),
        None,
        "promptAudioBase64",
    )?;
    let meta = run_voice_blocking(move |store| {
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
            .map_err(map_api_err(StatusCode::BAD_REQUEST, "voice_save_failed"))?;
        invalidate_cosyvoice3_cache(&name_str);
        Ok(meta)
    })
    .await?;
    Ok((StatusCode::CREATED, Json(meta)).into_response())
}

pub(super) async fn handle_delete_voice(
    AxumPath(raw_name): AxumPath<String>,
) -> Result<Response, Response> {
    let name = parse_voice_name(&raw_name)?;
    let name_str = name.as_str().to_owned();
    run_voice_blocking(move |store| {
        store
            .delete(&name)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "voice_not_found"))?;
        invalidate_cosyvoice3_cache(name.as_str());
        Ok(())
    })
    .await?;
    Ok(Json(serde_json::json!({ "deleted": true, "name": name_str })).into_response())
}
