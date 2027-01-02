//! VoxCPM2 LoRA Recording Studio Dataset HTTP endpoints (`/v1/audio/datasets*`).

use axum::{
    Json,
    extract::Path as AxumPath,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use tensa_voxcpm::core::{ClipId, DatasetName, DatasetStore, RecordingStyle};

use super::default_true;
use crate::media_common::{
    ApiErrorTuple, bad_request, decode_base64_capped, map_api_err, run_blocking_api, wav_response,
};

fn parse_dataset_name(raw: &str) -> Result<DatasetName, Response> {
    DatasetName::parse(raw).map_err(|e| bad_request("invalid_dataset_name", e.to_string()))
}

fn parse_dataset_and_clip(
    raw_name: &str,
    raw_clip: &str,
) -> Result<(DatasetName, ClipId), Response> {
    Ok((
        parse_dataset_name(raw_name)?,
        ClipId::parse(raw_clip).map_err(|e| bad_request("invalid_clip_id", e.to_string()))?,
    ))
}

async fn run_dataset_blocking<T, F>(f: F) -> Result<T, Response>
where
    T: Send + 'static,
    F: FnOnce(DatasetStore) -> Result<T, ApiErrorTuple> + Send + 'static,
{
    run_blocking_api("dataset_worker_panicked", move || {
        let store = DatasetStore::open(DatasetStore::default_dir()).map_err(map_api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "dataset_store_error",
        ))?;
        f(store)
    })
    .await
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
        other => Err(bad_request(
            "invalid_recording_style",
            format!(
                "unsupported recording style `{other}` (expected natural|podcast|energetic|calm)"
            ),
        )),
    }
}

pub(super) async fn handle_list_datasets() -> Result<Response, Response> {
    let list = run_dataset_blocking(|s| {
        s.list().map_err(map_api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "dataset_list_failed",
        ))
    })
    .await?;
    Ok(Json(serde_json::json!({ "datasets": list })).into_response())
}

pub(super) async fn handle_create_dataset(
    Json(req): Json<CreateDatasetRequest>,
) -> Result<Response, Response> {
    let name = parse_dataset_name(&req.name)?;
    let record = run_dataset_blocking(move |s| {
        s.create(name, req.description, req.seed_default_prompts)
            .map_err(map_api_err(
                StatusCode::BAD_REQUEST,
                "dataset_create_failed",
            ))
    })
    .await?;
    Ok((StatusCode::CREATED, Json(record)).into_response())
}

pub(super) async fn handle_get_dataset(
    AxumPath(raw_name): AxumPath<String>,
) -> Result<Response, Response> {
    let name = parse_dataset_name(&raw_name)?;
    let record = run_dataset_blocking(move |s| {
        s.get(&name)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "dataset_not_found"))
    })
    .await?;
    Ok(Json(record).into_response())
}

pub(super) async fn handle_delete_dataset(
    AxumPath(raw_name): AxumPath<String>,
) -> Result<Response, Response> {
    let name = parse_dataset_name(&raw_name)?;
    run_dataset_blocking(move |s| {
        s.delete(&name)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "dataset_not_found"))
    })
    .await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

pub(super) async fn handle_add_dataset_clips(
    AxumPath(raw_name): AxumPath<String>,
    Json(req): Json<AddClipsRequest>,
) -> Result<Response, Response> {
    let name = parse_dataset_name(&raw_name)?;
    let style = parse_recording_style(&req.style)?;
    let clips = run_dataset_blocking(move |s| {
        s.add_clips(&name, style, &req.text, req.auto_split)
            .map_err(map_api_err(StatusCode::BAD_REQUEST, "add_clips_failed"))
    })
    .await?;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "clips": clips })),
    )
        .into_response())
}

pub(super) async fn handle_update_dataset_clip(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
    Json(req): Json<UpdateClipRequest>,
) -> Result<Response, Response> {
    let (name, clip_id) = parse_dataset_and_clip(&raw_name, &raw_clip)?;
    let style = req
        .style
        .as_deref()
        .map(parse_recording_style)
        .transpose()?;
    let clip = run_dataset_blocking(move |s| {
        s.update_clip(&name, &clip_id, req.text, style)
            .map_err(map_api_err(StatusCode::BAD_REQUEST, "update_clip_failed"))
    })
    .await?;
    Ok(Json(clip).into_response())
}

pub(super) async fn handle_delete_dataset_clip(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
) -> Result<Response, Response> {
    let (name, clip_id) = parse_dataset_and_clip(&raw_name, &raw_clip)?;
    run_dataset_blocking(move |s| {
        s.delete_clip(&name, &clip_id)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "clip_not_found"))
    })
    .await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

pub(super) async fn handle_get_dataset_clip_audio(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
) -> Result<Response, Response> {
    let (name, clip_id) = parse_dataset_and_clip(&raw_name, &raw_clip)?;
    let bytes = run_dataset_blocking(move |s| {
        s.read_clip_audio(&name, &clip_id)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "clip_audio_not_found"))
    })
    .await?;
    Ok(wav_response(bytes))
}

pub(super) async fn handle_save_dataset_clip_audio(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
    Json(req): Json<SaveClipAudioRequest>,
) -> Result<Response, Response> {
    let (name, clip_id) = parse_dataset_and_clip(&raw_name, &raw_clip)?;
    if req.audio_wav_base64.trim().is_empty() {
        return Err(bad_request(
            "missing_audio",
            "audioWavBase64 must not be empty",
        ));
    }
    let wav_bytes = decode_base64_capped(&req.audio_wav_base64, None, "audioWavBase64")?;
    let clip = run_dataset_blocking(move |s| {
        s.save_clip_audio(&name, &clip_id, &wav_bytes)
            .map_err(map_api_err(
                StatusCode::BAD_REQUEST,
                "save_clip_audio_failed",
            ))
    })
    .await?;
    Ok(Json(clip).into_response())
}

pub(super) async fn handle_clear_dataset_clip_audio(
    AxumPath((raw_name, raw_clip)): AxumPath<(String, String)>,
) -> Result<Response, Response> {
    let (name, clip_id) = parse_dataset_and_clip(&raw_name, &raw_clip)?;
    let clip = run_dataset_blocking(move |s| {
        s.clear_clip_audio(&name, &clip_id)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "clip_not_found"))
    })
    .await?;
    Ok(Json(clip).into_response())
}

pub(super) async fn handle_export_dataset(
    AxumPath(raw_name): AxumPath<String>,
) -> Result<Response, Response> {
    let name = parse_dataset_name(&raw_name)?;
    let summary = run_dataset_blocking(move |s| {
        s.export_voxcpm2(&name).map_err(map_api_err(
            StatusCode::BAD_REQUEST,
            "dataset_export_failed",
        ))
    })
    .await?;
    Ok(Json(summary).into_response())
}
