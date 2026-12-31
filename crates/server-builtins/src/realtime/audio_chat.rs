//! `POST /v1/realtime/chat` — OpenAI-style multimodal `input_audio` HTTP endpoint.

use std::sync::atomic::AtomicBool;

use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};
use tensa_fish_realtime::{
    duplex::{WireAudioFormat, decode_wire_audio, resample_linear},
    thinker::{
        GenerateOptions, ParsedToolCall, ThinkerMessage, ThinkerStreamEvent, render_thinker_prompt,
    },
};
use tensa_runtime::AcquireOptions;

use super::{LoadedFishThinker, RealtimeRouterState};

#[derive(Debug, Deserialize)]
pub(super) struct AudioChatRequest {
    messages: Vec<AudioChatMessage>,
    #[serde(default)]
    tools: Vec<serde_json::Value>,
    #[serde(default = "default_enable_thinking")]
    enable_thinking: bool,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct AudioChatMessage {
    role: String,
    content: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct AudioChatResponse {
    model: String,
    content: String,
    reasoning_content: String,
    tool_calls: Vec<ParsedToolCall>,
    generated_tokens: usize,
}

const fn default_enable_thinking() -> bool {
    true
}

const fn default_max_tokens() -> usize {
    512
}

pub(super) async fn post_realtime_audio_chat(
    State(state): State<RealtimeRouterState>,
    Json(req): Json<AudioChatRequest>,
) -> Response {
    let lease = match state
        .models
        .acquire(&state.thinker_model_id, AcquireOptions::default())
        .await
    {
        Ok(l) => l,
        Err(err) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response();
        }
    };
    let Some(thinker_loaded) = lease.downcast_ref::<LoadedFishThinker>() else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "registered thinker model has unexpected type" })),
        )
            .into_response();
    };
    let thinker = thinker_loaded.model();
    let model_id = state.thinker_model_id.clone();

    let mut messages = Vec::with_capacity(req.messages.len());
    for msg in &req.messages {
        match parse_audio_chat_message(msg) {
            Ok(m) => messages.push(m),
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": err })),
                )
                    .into_response();
            }
        }
    }

    let max_tokens = req.max_tokens.clamp(1, 2048);
    let enable_thinking = req.enable_thinking;
    let tools = req.tools;

    let res = tokio::task::spawn_blocking(move || -> Result<AudioChatResponse, String> {
        let tok = thinker
            .tokenizer()
            .ok_or_else(|| "Thinker checkpoint is missing tokenizer.json".to_owned())?;
        let rendered = render_thinker_prompt(
            tok,
            &messages,
            &tools,
            thinker.config().audio_pad_token_id,
            enable_thinking,
        )
        .map_err(|e| e.to_string())?;
        let mut cache = thinker.new_cache(4096).map_err(|e| e.to_string())?;
        let clips: Vec<&[f32]> = rendered.audio_clips_16k.iter().map(Vec::as_slice).collect();
        let cancel = AtomicBool::new(false);
        let opts = GenerateOptions {
            max_new_tokens: max_tokens,
            stop_token_ids: Vec::new(),
            starts_in_thinking: rendered.starts_in_thinking,
        };
        let mut content = String::new();
        let mut reasoning_content = String::new();
        let mut tool_calls = Vec::new();
        let generated = thinker
            .generate_stream(
                &mut cache,
                &rendered.token_ids,
                &clips,
                &opts,
                &cancel,
                |ev| match ev {
                    ThinkerStreamEvent::ThinkingDelta(s) => reasoning_content.push_str(&s),
                    ThinkerStreamEvent::SpeakDelta(s) => content.push_str(&s),
                    ThinkerStreamEvent::ToolCall(c) => tool_calls.push(c),
                },
            )
            .map_err(|e| e.to_string())?;
        Ok(AudioChatResponse {
            model: model_id,
            content: content.trim().to_owned(),
            reasoning_content: reasoning_content.trim().to_owned(),
            tool_calls,
            generated_tokens: generated.len(),
        })
    })
    .await;
    drop(lease);

    match res {
        Ok(Ok(body)) => (StatusCode::OK, Json(body)).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

fn parse_audio_chat_message(msg: &AudioChatMessage) -> Result<ThinkerMessage, String> {
    match msg.role.as_str() {
        "system" => Ok(ThinkerMessage::System(
            msg.content.as_str().unwrap_or_default().to_owned(),
        )),
        "assistant" => Ok(ThinkerMessage::Assistant {
            content: msg.content.as_str().unwrap_or_default().to_owned(),
            reasoning: None,
            tool_calls: Vec::new(),
        }),
        "tool" => Ok(ThinkerMessage::ToolResult {
            content: msg.content.as_str().unwrap_or_default().to_owned(),
        }),
        "user" => {
            if let Some(s) = msg.content.as_str() {
                return Ok(ThinkerMessage::UserText(s.to_owned()));
            }
            let Some(parts) = msg.content.as_array() else {
                return Err("user content must be string or array of content parts".to_owned());
            };
            let mut audio_16k: Option<Vec<f32>> = None;
            let mut text_parts = Vec::new();
            for part in parts {
                let kind = part.get("type").and_then(serde_json::Value::as_str);
                match kind {
                    Some("text") => {
                        if let Some(t) = part.get("text").and_then(serde_json::Value::as_str) {
                            text_parts.push(t.to_owned());
                        }
                    }
                    Some("input_audio") => {
                        let ia = part
                            .get("input_audio")
                            .ok_or_else(|| "missing input_audio object".to_owned())?;
                        let data_b64 = ia
                            .get("data")
                            .and_then(serde_json::Value::as_str)
                            .ok_or_else(|| "missing input_audio.data".to_owned())?;
                        let fmt = ia
                            .get("format")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("wav");
                        let pcm = decode_input_audio_16k(data_b64, fmt)?;
                        audio_16k = Some(pcm);
                    }
                    _ => {}
                }
            }
            let suffix = if text_parts.is_empty() {
                None
            } else {
                Some(text_parts.join("\n"))
            };
            if let Some(pcm_16k) = audio_16k {
                Ok(ThinkerMessage::UserAudio {
                    pcm_16k,
                    text_suffix: suffix,
                })
            } else {
                Ok(ThinkerMessage::UserText(suffix.unwrap_or_default()))
            }
        }
        other => Err(format!("unsupported message role `{other}`")),
    }
}

fn decode_input_audio_16k(b64: &str, format: &str) -> Result<Vec<f32>, String> {
    let bytes = BASE64
        .decode(b64)
        .map_err(|e| format!("invalid base64 audio: {e}"))?;
    if format.eq_ignore_ascii_case("pcm16") {
        let samples = decode_wire_audio(b64, WireAudioFormat::Pcm16_24k)?;
        return Ok(samples);
    }
    // Minimal RIFF/WAV PCM16 / Float32 decoder (handles mono/stereo at any sample rate -> 16 kHz).
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("expected RIFF/WAVE or pcm16 audio payload".to_owned());
    }
    let mut pos = 12_usize;
    let mut audio_format = 1_u16;
    let mut channels = 1_u16;
    let mut sample_rate = 16_000_u32;
    let mut bits_per_sample = 16_u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        if id == b"fmt " && body_end - body_start >= 16 {
            let b = &bytes[body_start..body_end];
            audio_format = u16::from_le_bytes([b[0], b[1]]);
            channels = u16::from_le_bytes([b[2], b[3]]).max(1);
            sample_rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]).max(1);
            bits_per_sample = u16::from_le_bytes([b[14], b[15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
            break;
        }
        pos = body_end + (size & 1);
    }

    let raw = data_slice.ok_or_else(|| "WAV missing data chunk".to_owned())?;
    let ch = usize::from(channels);
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let samples: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from(i16::from_le_bytes(c)) / 32_768.0)
                .collect();
            samples
                .chunks_exact(ch)
                .map(|frame| frame.iter().sum::<f32>() / (ch as f32))
                .collect()
        }
        (3, 32) => {
            let samples: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            samples
                .chunks_exact(ch)
                .map(|frame| frame.iter().sum::<f32>() / (ch as f32))
                .collect()
        }
        _ => {
            return Err(format!(
                "unsupported WAV encoding format={audio_format} bits={bits_per_sample}"
            ));
        }
    };
    Ok(resample_linear(&mono, sample_rate as usize, 16_000))
}
