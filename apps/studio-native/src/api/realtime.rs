//! The Realtime voice agent's wire: `WS /v1/realtime`, which speaks the
//! duplex protocol (the session the caller configures, the audio it appends,
//! the events the server sends back), and `POST /v1/realtime/chat`, which
//! answers a recorded clip in one go.

use serde::{Deserialize, Serialize};

use crate::{
    api::client::{self, ApiResult},
    store,
};

/// The events the server sends down `WS /v1/realtime`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "type")]
pub enum ServerEvent {
    /// The session exists; the three models are resident.
    #[serde(rename = "session.created")]
    SessionCreated {
        /// What the session is called.
        #[serde(default)]
        session_id: String,
        /// The models behind it.
        #[serde(default)]
        model: String,
    },
    /// The session took its configuration.
    #[serde(rename = "session.updated")]
    SessionUpdated {
        /// What the session is called.
        #[serde(default)]
        session_id: String,
    },
    /// The caller started to speak (the turn detector's decision).
    #[serde(rename = "input_audio_buffer.speech_started")]
    SpeechStarted {
        /// Where in the stream the speech began.
        #[serde(default)]
        audio_start_ms: u64,
    },
    /// The caller stopped speaking.
    #[serde(rename = "input_audio_buffer.speech_stopped")]
    SpeechStopped {
        /// Where in the stream the speech ended.
        #[serde(default)]
        audio_end_ms: u64,
    },
    /// The assistant started a reply.
    #[serde(rename = "response.created")]
    ResponseCreated {
        /// What the reply is called.
        #[serde(default)]
        response_id: String,
    },
    /// A piece of the reply's audio: base64 of 24 kHz signed 16-bit mono.
    #[serde(rename = "response.audio.delta")]
    ResponseAudioDelta {
        /// What the reply is called.
        #[serde(default)]
        response_id: String,
        /// The audio, as base64.
        #[serde(default)]
        delta: String,
    },
    /// A piece of the reply's words.
    #[serde(rename = "response.audio_transcript.delta")]
    ResponseAudioTranscriptDelta {
        /// What the reply is called.
        #[serde(default)]
        response_id: String,
        /// The words.
        #[serde(default)]
        delta: String,
    },
    /// The assistant called a tool.
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallArgumentsDone {
        /// What the reply is called.
        #[serde(default)]
        response_id: String,
        /// What the call is called.
        #[serde(default)]
        call_id: String,
        /// The tool's name.
        #[serde(default)]
        name: String,
        /// The tool's arguments, as JSON.
        #[serde(default)]
        arguments: String,
    },
    /// The reply ended (spoken to the end, or cut by a barge-in).
    #[serde(rename = "response.done")]
    ResponseDone {
        /// What the reply is called.
        #[serde(default)]
        response_id: String,
        /// `completed`, `cancelled`, or what the server says.
        #[serde(default)]
        status: String,
        /// What the turn detector heard of the caller.
        #[serde(default)]
        heard_transcript: String,
    },
    /// Something went wrong.
    #[serde(rename = "error")]
    Error(ErrorEvent),
}

/// The body of an [`ServerEvent::Error`].
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename = "error")]
pub struct ErrorEvent {
    /// The code the server gives the failure, if it gave one.
    #[serde(rename = "error", default)]
    pub error: ErrorBody,
}

/// An error's code and message.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct ErrorBody {
    /// The code.
    #[serde(default)]
    pub code: String,
    /// What happened, in words.
    #[serde(default)]
    pub message: String,
}

impl ErrorBody {
    /// The code, or `"error"` when the server gave none (as the web Studio
    /// reads it: `msg.error?.code ?? "error"`).
    #[must_use]
    pub fn code_or_fallback(&self) -> &str {
        fallback(&self.code, "error")
    }

    /// The message, or `"unknown"` when the server gave none.
    #[must_use]
    pub fn message_or_fallback(&self) -> &str {
        fallback(&self.message, "unknown")
    }
}

/// `value` when it says something, else `fallback`.
fn fallback<'a>(value: &'a str, fallback: &'a str) -> &'a str {
    if value.is_empty() { fallback } else { value }
}

/// The client's `session.update`: the instructions, optional saved `voice`, and both audio
/// formats.
#[must_use]
pub fn session_update(instructions: &str, voice: Option<&str>) -> String {
    let mut session = serde_json::json!({
        "instructions": instructions,
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
    });
    if let Some(v) = voice.map(str::trim).filter(|s| !s.is_empty())
        && let Some(obj) = session.as_object_mut()
    {
        obj.insert("voice".to_owned(), serde_json::Value::String(v.to_owned()));
    }
    serde_json::json!({
        "type": "session.update",
        "session": session,
    })
    .to_string()
}

/// The client's `input_audio_buffer.append` of `audio` (base64 PCM16).
#[must_use]
pub fn append_audio(audio: &str) -> String {
    serde_json::json!({
        "type": "input_audio_buffer.append",
        "audio": audio,
    })
    .to_string()
}

/// The client's `response.cancel`: cut the reply being spoken.
#[must_use]
pub fn response_cancel() -> String {
    serde_json::json!({ "type": "response.cancel" }).to_string()
}

/// `WS /v1/realtime` on the configured server.
#[must_use]
pub fn ws_url() -> String {
    let http = store::url("/v1/realtime");
    http.replacen("http://", "ws://", 1)
        .replacen("https://", "wss://", 1)
}

/// A message of `POST /v1/realtime/chat`.
#[derive(Debug, Clone, Serialize)]
pub struct AudioChatMessage {
    /// `system` or `user`.
    pub role: String,
    /// A string, or the user's array of parts (the clip and its text).
    pub content: serde_json::Value,
}

/// What `POST /v1/realtime/chat` takes: a conversation with a clip in it.
#[derive(Debug, Clone, Serialize)]
pub struct AudioChatRequest {
    /// The messages so far.
    pub messages: Vec<AudioChatMessage>,
    /// Whether the model thinks before answering.
    pub enable_thinking: bool,
    /// The most tokens the answer may run.
    pub max_tokens: usize,
}

/// A tool call the model made.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// The tool's name.
    pub name: String,
    /// The tool's arguments.
    pub arguments: serde_json::Value,
}

/// What `POST /v1/realtime/chat` answers.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct AudioChatResult {
    /// The model that answered.
    pub model: String,
    /// The answer.
    pub content: String,
    /// The thinking before it, if any.
    #[serde(default)]
    pub reasoning_content: String,
    /// The tools it called.
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    /// How many tokens it made.
    pub generated_tokens: usize,
}

/// Asks the thinker to answer `request` in one go.
///
/// # Errors
///
/// [`client::ApiError::Network`], [`client::ApiError::Http`] or
/// [`client::ApiError::Encode`].
pub async fn audio_chat(request: &AudioChatRequest) -> ApiResult<AudioChatResult> {
    let body = client::json(request)?;
    client::write("POST", "/v1/realtime/chat", &body).await
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_read_every_event_the_server_sends() {
        let created: ServerEvent = serde_json::from_str(
            r#"{"type":"session.created","session_id":"s-1","model":"fish+voxcpm2"}"#,
        )
        .unwrap();
        assert_eq!(
            created,
            ServerEvent::SessionCreated {
                session_id: "s-1".to_owned(),
                model: "fish+voxcpm2".to_owned(),
            }
        );
        let delta: ServerEvent = serde_json::from_str(
            r#"{"type":"response.audio.delta","response_id":"r-1","delta":"AAAA"}"#,
        )
        .unwrap();
        assert!(matches!(delta, ServerEvent::ResponseAudioDelta { delta, .. } if delta == "AAAA"));
        let done: ServerEvent = serde_json::from_str(
            r#"{"type":"response.done","response_id":"r-1","status":"cancelled","heard_transcript":"hi"}"#,
        )
        .unwrap();
        assert!(matches!(done, ServerEvent::ResponseDone { status, .. } if status == "cancelled"));
        let error: ServerEvent = serde_json::from_str(
            r#"{"type":"error","error":{"code":"invalid_audio","message":"odd bytes"}}"#,
        )
        .unwrap();
        assert!(
            matches!(error, ServerEvent::Error(ErrorEvent { error: ErrorBody { code, .. } }) if code == "invalid_audio")
        );
    }

    #[test]
    fn test_should_read_a_response_done_without_its_heard_transcript() {
        let done: ServerEvent = serde_json::from_str(
            r#"{"type":"response.done","response_id":"r-1","status":"completed"}"#,
        )
        .unwrap();
        assert!(
            matches!(done, ServerEvent::ResponseDone { status, heard_transcript, .. } if status == "completed" && heard_transcript.is_empty())
        );
        let bare: ServerEvent = serde_json::from_str(r#"{"type":"response.done"}"#).unwrap();
        assert!(matches!(bare, ServerEvent::ResponseDone { .. }));
    }

    #[test]
    fn test_should_read_an_error_without_its_code_or_message() {
        let error: ServerEvent =
            serde_json::from_str(r#"{"type":"error","error":{"message":"odd bytes"}}"#).unwrap();
        let ServerEvent::Error(ErrorEvent { error }) = error else {
            panic!("not an error event");
        };
        assert_eq!(error.code_or_fallback(), "error");
        assert_eq!(error.message_or_fallback(), "odd bytes");
        let bare: ServerEvent = serde_json::from_str(r#"{"type":"error"}"#).unwrap();
        let ServerEvent::Error(ErrorEvent { error }) = bare else {
            panic!("not an error event");
        };
        assert_eq!(error.code_or_fallback(), "error");
        assert_eq!(error.message_or_fallback(), "unknown");
    }

    #[test]
    fn test_should_read_turn_events_without_their_fields() {
        let started: ServerEvent =
            serde_json::from_str(r#"{"type":"input_audio_buffer.speech_started"}"#).unwrap();
        assert!(matches!(
            started,
            ServerEvent::SpeechStarted { audio_start_ms: 0 }
        ));
        let call: ServerEvent = serde_json::from_str(
            r#"{"type":"response.function_call_arguments.done","name":"look_up"}"#,
        )
        .unwrap();
        assert!(
            matches!(call, ServerEvent::FunctionCallArgumentsDone { call_id, arguments, .. } if call_id.is_empty() && arguments.is_empty())
        );
    }

    #[test]
    fn test_should_write_the_clients_events_as_the_server_reads_them() {
        let update: serde_json::Value =
            serde_json::from_str(&session_update("Be brief.", None)).unwrap();
        assert_eq!(
            update,
            serde_json::json!({
                "type": "session.update",
                "session": {
                    "instructions": "Be brief.",
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                },
            })
        );
        let with_voice: serde_json::Value =
            serde_json::from_str(&session_update("Be brief.", Some("narrator"))).unwrap();
        assert_eq!(
            with_voice["session"]["voice"],
            serde_json::Value::String("narrator".to_owned())
        );
        let append: serde_json::Value = serde_json::from_str(&append_audio("AAAA")).unwrap();
        assert_eq!(
            append,
            serde_json::json!({"type": "input_audio_buffer.append", "audio": "AAAA"})
        );
        let cancel: serde_json::Value = serde_json::from_str(&response_cancel()).unwrap();
        assert_eq!(cancel, serde_json::json!({"type": "response.cancel"}));
    }
}
