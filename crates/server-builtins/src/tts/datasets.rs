//! VoxCPM2 LoRA Recording Studio Dataset HTTP endpoints (`/v1/audio/datasets*`).

use axum::{
    Json,
    extract::Path as AxumPath,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::Deserialize;
use tensa_server::routes::api_error;
use tensa_voxcpm::core::{ClipId, DatasetName, DatasetStore, RecordingStyle};

use super::default_true;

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
pub(super) struct CreateDatasetRequest {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default = "default_true", alias = "seed_default_prompts")]
    seed_default_prompts: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct AddClipsRequest {
    style: String,
    text: String,
    #[serde(default = "default_true", alias = "auto_split")]
    auto_split: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct UpdateClipRequest {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    style: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct SaveClipAudioRequest {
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

pub(super) async fn handle_list_datasets() -> Response {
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

pub(super) async fn handle_create_dataset(Json(req): Json<CreateDatasetRequest>) -> Response {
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

pub(super) async fn handle_get_dataset(AxumPath(raw_name): AxumPath<String>) -> Response {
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

pub(super) async fn handle_delete_dataset(AxumPath(raw_name): AxumPath<String>) -> Response {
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

pub(super) async fn handle_add_dataset_clips(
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

pub(super) async fn handle_update_dataset_clip(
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

pub(super) async fn handle_delete_dataset_clip(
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

pub(super) async fn handle_get_dataset_clip_audio(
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

pub(super) async fn handle_save_dataset_clip_audio(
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

pub(super) async fn handle_clear_dataset_clip_audio(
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

pub(super) async fn handle_export_dataset(AxumPath(raw_name): AxumPath<String>) -> Response {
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
