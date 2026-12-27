//! The Realtime page's state: a full-duplex call over `WS /v1/realtime` (the
//! microphone in, the speaker out, the events on a timeline), and the
//! one-shot speech-in reasoning test over `POST /v1/realtime/chat`.

use std::sync::{Arc, Mutex, OnceLock};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use futures_util::{SinkExt as _, StreamExt as _};
use nsh_core::prelude::*;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;

use crate::{
    api::{
        dto::unix_millis,
        realtime::{self, AudioChatMessage, AudioChatRequest, AudioChatResult, ServerEvent},
    },
    audio::{mic::MicStream, output::PcmPlayer},
    store::{self, media as runner},
};

/// The web Studio's first instructions.
pub const DEFAULT_INSTRUCTIONS: &str = "You are a concise, natural real-time voice assistant \
                                        running locally on Tensa. Reply briefly in the caller's \
                                        language.";

/// How many events the timeline keeps.
const TIMELINE_CAP: usize = 80;

/// Where the call is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallState {
    /// No socket, no microphone.
    Disconnected,
    /// Loading the models and opening the socket.
    Connecting,
    /// Connected and listening.
    Idle,
    /// The caller is speaking (the turn detector says so).
    UserSpeaking,
    /// The assistant is speaking.
    AssistantSpeaking,
}

impl CallState {
    /// The word the badge shows.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Disconnected => "DISCONNECTED",
            Self::Connecting => "CONNECTING",
            Self::Idle => "IDLE",
            Self::UserSpeaking => "USER SPEAKING",
            Self::AssistantSpeaking => "ASSISTANT SPEAKING",
        }
    }
}

/// What an event on the timeline is about, which decides its colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// The session's own life.
    System,
    /// What the caller did.
    User,
    /// What the assistant did.
    Assistant,
    /// A tool call.
    Tool,
    /// A failure.
    Error,
}

/// One line of the timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineItem {
    /// Its order.
    pub id: u64,
    /// When it happened: the local wall clock, `HH:MM:SS` (as the web
    /// Studio's `toLocaleTimeString`).
    pub at: String,
    /// What it is about.
    pub kind: EventKind,
    /// Its name.
    pub label: String,
    /// What it says.
    pub detail: String,
}

/// The Realtime page's state.
#[derive(Debug, Clone, PartialEq)]
pub struct RealtimeState {
    /// Where the call is.
    pub call: CallState,
    /// The system instructions sent at the start of a call.
    pub instructions: String,
    /// Optional saved voice sent in `session.update` (used by `CosyVoice3` / voice-conditioned
    /// talkers).
    pub voice: Option<String>,
    /// How loud the microphone is, 0..1.
    pub mic_level: f32,
    /// The events so far, newest first.
    pub timeline: Vec<TimelineItem>,
    /// The words of the reply being spoken.
    pub live_transcript: String,
    /// The clip picked for the reasoning test, as base64, and its name.
    pub wav: Option<(String, String)>,
    /// The optional instruction after the clip.
    pub chat_prompt: String,
    /// Whether the thinker is answering.
    pub chat_busy: bool,
    /// What it answered.
    pub chat_result: Option<AudioChatResult>,
    /// Why it could not.
    pub chat_error: Option<String>,
}

impl Default for RealtimeState {
    fn default() -> Self {
        Self {
            call: CallState::Disconnected,
            instructions: DEFAULT_INSTRUCTIONS.to_owned(),
            voice: None,
            mic_level: 0.0,
            timeline: Vec::new(),
            live_transcript: String::new(),
            wav: None,
            chat_prompt: String::new(),
            chat_busy: false,
            chat_result: None,
            chat_error: None,
        }
    }
}

/// What the running call is told from the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Command {
    /// Cut the reply being spoken.
    Interrupt,
    /// End the call.
    HangUp,
}

/// The running call's inbox, if there is a call.
static COMMANDS: Mutex<Option<mpsc::Sender<Command>>> = Mutex::new(None);

/// Opens what a call hears and plays through; the devices, or what
/// [`set_call_audio`] put in their place.
type CallAudioOpener = Arc<dyn Fn() -> Result<(MicStream, PcmPlayer), String> + Send + Sync>;

/// The opener of a call's audio, when a headless run gave one.
static CALL_AUDIO: Mutex<Option<CallAudioOpener>> = Mutex::new(None);
/// The local time zone's offset from UTC, in minutes, read from the system
/// once; `None` until read, and `0` (UTC) when the system cannot say.
static LOCAL_OFFSET: OnceLock<i32> = OnceLock::new();

/// The Realtime page's state.
#[must_use]
pub fn realtime() -> Signal<RealtimeState> {
    global()
}

fn update(change: impl FnOnce(&mut RealtimeState) + 'static) {
    realtime().update(|state| change(state));
}

/// The local time zone's offset from UTC, in minutes.
///
/// There is no time-zone API in the dependencies, so the system's `date +%z`
/// is read once (as the chat page reads `date +%H`); a system that cannot
/// answer gets UTC.
fn local_offset_minutes() -> i32 {
    *LOCAL_OFFSET.get_or_init(read_local_offset_minutes)
}

/// What `date +%z` says (`+0800`, `-0530`), as minutes.
fn read_local_offset_minutes() -> i32 {
    #[allow(clippy::disallowed_types)]
    // the system's `date` once; there is no time-zone API without a new dependency
    let mut command = std::process::Command::new("date");
    command
        .arg("+%z")
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|text| parse_offset_minutes(text.trim()))
        .unwrap_or(0)
}

/// `+0800` or `-0530` as minutes east of UTC; `None` for anything else.
fn parse_offset_minutes(text: &str) -> Option<i32> {
    let sign = match text.chars().next()? {
        '+' => 1,
        '-' => -1,
        _ => return None,
    };
    let digits = text.get(1..5)?;
    if digits.len() != 4 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let hours: i32 = digits.get(0..2)?.parse().ok()?;
    let minutes: i32 = digits.get(2..4)?.parse().ok()?;
    Some(sign * (hours * 60 + minutes))
}

/// `unix_ms` on the local wall clock, `HH:MM:SS` (24-hour, as
/// `toLocaleTimeString([], { hour12: false })` writes it).
fn wall_clock(unix_ms: u64, offset_minutes: i32) -> String {
    let offset = i64::from(offset_minutes) * 60;
    let local = i64::try_from(unix_ms / 1000)
        .unwrap_or(i64::MAX)
        .saturating_add(offset);
    let seconds_of_day = local.rem_euclid(86_400);
    let (hour, minute, second) = (
        seconds_of_day / 3600,
        seconds_of_day / 60 % 60,
        seconds_of_day % 60,
    );
    format!("{hour:02}:{minute:02}:{second:02}")
}

/// Now on the local wall clock, `HH:MM:SS`.
fn now_clock() -> String {
    wall_clock(unix_millis(), local_offset_minutes())
}

/// Puts `opener` in the devices' place for every call from now on: what a
/// headless run does, which has no microphone or speaker to open and must
/// not ask for them. It runs off the engine thread, as the devices do.
pub fn set_call_audio(opener: CallAudioOpener) {
    if let Ok(mut slot) = CALL_AUDIO.lock() {
        *slot = Some(opener);
    } else {
        log::warn!("call audio: the opener's slot is poisoned; the devices stay");
    }
}

/// Opens a call's audio: the headless run's opener, else the devices.
fn open_call_audio() -> Result<(MicStream, PcmPlayer), String> {
    let opener = CALL_AUDIO.lock().ok().and_then(|slot| slot.clone());
    match opener {
        Some(opener) => opener(),
        None => MicStream::start().and_then(|microphone| {
            PcmPlayer::start(crate::audio::mic::WIRE_RATE).map(|speaker| (microphone, speaker))
        }),
    }
}

/// Hands the running call a command, if there is one.
fn send(command: Command) {
    let sender = COMMANDS.lock().ok().and_then(|guard| guard.clone());
    if let Some(sender) = sender {
        let _ = sender.try_send(command);
    }
}

/// Notes an event on the timeline, newest first.
fn note(kind: EventKind, label: impl Into<String>, detail: impl Into<String>) {
    let (label, detail) = (label.into(), detail.into());
    update(move |state| {
        let id = state.timeline.first().map_or(0, |first| first.id + 1);
        state.timeline.insert(
            0,
            TimelineItem {
                id,
                at: now_clock(),
                kind,
                label,
                detail,
            },
        );
        state.timeline.truncate(TIMELINE_CAP);
    });
}

/// Opens a call: the microphone, the speaker and the socket, until the page
/// hangs up or the server closes.
pub fn start_call() {
    if realtime().with(|state| state.call) != CallState::Disconnected {
        return;
    }
    let (instructions, selected_voice) =
        realtime().with(|state| (state.instructions.clone(), state.voice.clone()));
    let voice = selected_voice.filter(|v| !v.trim().is_empty()).or_else(|| {
        store::speech::voices().with(|list| list.voices.first().map(|v| v.name.clone()))
    });
    // As the web Studio: a new call clears only the live transcript; the
    // timeline goes on, newest first, and keeps its last [`TIMELINE_CAP`].
    update(|state| {
        state.call = CallState::Connecting;
        state.live_transcript.clear();
    });
    let talker_label = talker_model().map_or("CosyVoice3 / VoxCPM2", |model| {
        if model.descriptor.family == "cosyvoice3" {
            "CosyVoice3"
        } else {
            "VoxCPM2"
        }
    });
    note(
        EventKind::System,
        "Connecting",
        format!("Opening WS /v1/realtime (ATD + Thinker + {talker_label})..."),
    );
    let (tx, rx) = mpsc::channel::<Command>(8);
    if let Ok(mut commands) = COMMANDS.lock() {
        *commands = Some(tx);
    }
    runner::root_spawn(async move {
        run_call(instructions, voice, rx).await;
        if let Ok(mut commands) = COMMANDS.lock() {
            commands.take();
        }
    });
}

/// Ends the call.
pub fn stop_call() {
    send(Command::HangUp);
}

/// Cuts the reply being spoken.
pub fn interrupt() {
    send(Command::Interrupt);
}

/// Changes the instructions sent at the start of the next call.
pub fn set_instructions(instructions: &str) {
    let instructions = instructions.to_owned();
    update(move |state| state.instructions = instructions);
}

/// Changes the saved voice sent in `session.update` at the start of the next call.
pub fn set_voice(voice: Option<String>) {
    update(move |state| state.voice = voice);
}

/// Picks the WAV the reasoning test hears.
pub fn pick_wav() {
    runner::root_spawn(async move {
        let filter = nsh_core::file_dialog::FileFilter::new("WAV", ["wav"]);
        let picked =
            store::pick_paths(nsh_core::file_dialog::OpenDialog::files().filter(filter)).await;
        let Some(path) = picked
            .unwrap_or_else(|error| {
                log::warn!("realtime wav: {error}");
                None
            })
            .and_then(|paths| paths.into_iter().next())
        else {
            return;
        };
        let bytes = tokio::fs::read(&path).await.unwrap_or_default();
        let name = path.file_name().map_or_else(
            || "clip.wav".to_owned(),
            |name| name.to_string_lossy().into_owned(),
        );
        update(move |state| {
            state.wav = Some((name, BASE64.encode(bytes)));
            state.chat_result = None;
            state.chat_error = None;
        });
        // The pick is the run, as the web Studio's file input is: no second
        // press is needed the first time.
        run_audio_chat();
    });
}

/// Changes the instruction after the clip.
pub fn set_chat_prompt(prompt: &str) {
    let prompt = prompt.to_owned();
    update(move |state| state.chat_prompt = prompt);
}

/// Runs the reasoning test on the picked clip.
pub fn run_audio_chat() {
    let Some((name, data)) = realtime().with(|state| state.wav.clone()) else {
        return;
    };
    let (instructions, prompt) =
        realtime().with(|state| (state.instructions.clone(), state.chat_prompt.clone()));
    let mut content = vec![serde_json::json!({
        "type": "input_audio",
        "input_audio": { "data": data, "format": "wav" },
    })];
    if !prompt.trim().is_empty() {
        content.push(serde_json::json!({ "type": "text", "text": prompt.trim() }));
    }
    let request = AudioChatRequest {
        messages: vec![
            AudioChatMessage {
                role: "system".to_owned(),
                content: serde_json::Value::String(instructions),
            },
            AudioChatMessage {
                role: "user".to_owned(),
                content: serde_json::Value::Array(content),
            },
        ],
        enable_thinking: true,
        max_tokens: 512,
    };
    update(|state| {
        state.chat_busy = true;
        state.chat_error = None;
        state.chat_result = None;
    });
    runner::root_spawn(async move {
        let outcome = match realtime::audio_chat(&request).await {
            Ok(result) => {
                update(move |state| state.chat_result = Some(result));
                // The thinker answered: the runtime's models may have changed.
                store::refresh_runtime();
                Ok(())
            }
            Err(error) => Err(error.to_string()),
        };
        update(move |state| {
            state.chat_busy = false;
            if let Err(error) = outcome {
                state.chat_error = Some(format!("{name}: {error}"));
            }
        });
    });
}

/// The model behind `family`, as the runtime last described it.
#[must_use]
pub fn model_of(family: &str) -> Option<store::ModelSnapshot> {
    store::runtime().with(|state| {
        state
            .models
            .iter()
            .find(|model| model.descriptor.family == family)
            .cloned()
    })
}

/// Returns the active streaming Talker model (`cosyvoice3` or `voxcpm`), preferring one that is
/// already ready.
#[must_use]
pub fn talker_model() -> Option<store::ModelSnapshot> {
    store::runtime().with(|state| {
        state
            .models
            .iter()
            .find(|model| {
                matches!(model.descriptor.family.as_str(), "cosyvoice3" | "voxcpm")
                    && model.state == crate::api::dto::ModelState::Ready
            })
            .or_else(|| {
                state.models.iter().find(|model| {
                    matches!(model.descriptor.family.as_str(), "cosyvoice3" | "voxcpm")
                })
            })
            .cloned()
    })
}

/// Refreshes the runtime the three cards describe and the saved voices list.
pub fn load() {
    store::refresh_runtime();
    store::speech::reload_voices();
}

/// The call: the microphone's chunks go up, the server's events come down,
/// and the reply's audio goes to the speaker until it is cut or done.
async fn run_call(
    instructions: String,
    voice: Option<String>,
    mut commands: mpsc::Receiver<Command>,
) {
    let outcome = call(instructions, voice, &mut commands).await;
    update(|state| {
        state.call = CallState::Disconnected;
        state.mic_level = 0.0;
        state.live_transcript.clear();
    });
    match outcome {
        Ok(()) => note(
            EventKind::System,
            "Disconnected",
            "Realtime voice session closed",
        ),
        Err(error) => note(EventKind::Error, "Call Failed", error),
    }
}

async fn call(
    instructions: String,
    voice: Option<String>,
    commands: &mut mpsc::Receiver<Command>,
) -> Result<(), String> {
    // The socket first: when the models are not there, the microphone and
    // the speaker are never opened.
    let (socket, _) = tokio_tungstenite::connect_async(realtime::ws_url())
        .await
        .map_err(|error| format!("could not open /v1/realtime: {error}"))?;
    let (mut sink, mut stream) = socket.split();
    let (mut microphone, speaker) = store::off_thread(open_call_audio).await?;
    sink.send(Message::text(realtime::session_update(
        &instructions,
        voice.as_deref(),
    )))
    .await
    .map_err(|error| format!("could not configure the session: {error}"))?;
    // The session is configured: the models behind it are in use (the web
    // Studio's `onModelActivity`).
    store::refresh_runtime();
    let outcome = loop {
        tokio::select! {
            command = commands.recv() => {
                match command {
                    Some(Command::Interrupt) | None => {
                        sink.send(Message::text(realtime::response_cancel()))
                            .await
                            .map_err(|error| format!("could not cancel the reply: {error}"))?;
                        speaker.clear();
                        if command.is_none() {
                            break Ok(());
                        }
                    }
                    Some(Command::HangUp) => break Ok(()),
                }
            }
            Some(chunk) = microphone.chunks.recv() => {
                // As the web Studio's `onaudioprocess`: the meter follows
                // each block as it goes up.
                let level = (microphone.level() * 6.0).min(1.0);
                update(move |state| state.mic_level = level);
                sink.send(Message::text(realtime::append_audio(&pcm16_base64(&chunk))))
                    .await
                    .map_err(|error| format!("could not send the microphone: {error}"))?;
            }
            incoming = stream.next() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        handle_event(&text, &speaker);
                    }
                    Some(Ok(Message::Close(_))) | None => break Ok(()),
                    Some(Ok(_)) => {}
                    Some(Err(error)) => break Err(format!("the realtime socket failed: {error}")),
                }
            }
        }
    };
    let _ = sink.close().await;
    drop(speaker);
    microphone.stop();
    outcome
}

/// Acts on one server event.
fn handle_event(text: &str, speaker: &PcmPlayer) {
    let Ok(event) = serde_json::from_str::<ServerEvent>(text) else {
        log::debug!("realtime event not understood: {text}");
        return;
    };
    match event {
        ServerEvent::SessionCreated { model, session_id } => {
            update(|state| state.call = CallState::Idle);
            note(
                EventKind::System,
                "Session Ready",
                format!("{model} ({session_id})"),
            );
        }
        ServerEvent::SessionUpdated { .. } => {}
        ServerEvent::SpeechStarted { audio_start_ms } => {
            update(|state| state.call = CallState::UserSpeaking);
            // The caller's voice over the speaker's tail is what the model
            // hears: cut it, as the web Studio does.
            speaker.clear();
            note(
                EventKind::User,
                "Speech Started",
                format!("t={audio_start_ms} ms (ATD EV_TAKEN)"),
            );
        }
        ServerEvent::SpeechStopped { audio_end_ms } => {
            note(
                EventKind::User,
                "Turn End",
                format!("t={audio_end_ms} ms (ATD EV_TURN_END)"),
            );
        }
        ServerEvent::ResponseCreated { response_id } => {
            update(|state| {
                state.call = CallState::AssistantSpeaking;
                state.live_transcript.clear();
            });
            note(EventKind::Assistant, "Speaking", response_id);
        }
        ServerEvent::ResponseAudioDelta { delta, .. } => {
            if let Ok(pcm) = BASE64.decode(&delta) {
                speaker.push(&pcm);
            }
        }
        ServerEvent::ResponseAudioTranscriptDelta { delta, .. } => {
            update(move |state| {
                if state.live_transcript.is_empty() {
                    state.live_transcript = delta;
                } else {
                    state.live_transcript.push(' ');
                    state.live_transcript.push_str(&delta);
                }
            });
        }
        ServerEvent::FunctionCallArgumentsDone {
            name, arguments, ..
        } => {
            note(EventKind::Tool, format!("Tool: {name}"), arguments);
        }
        ServerEvent::ResponseDone {
            status,
            heard_transcript,
            ..
        } => {
            update(|state| state.call = CallState::Idle);
            note(
                EventKind::Assistant,
                if status == "cancelled" {
                    "Interrupted (Barge-in)"
                } else {
                    "Response Done"
                },
                if heard_transcript.is_empty() {
                    "(empty)".to_owned()
                } else {
                    heard_transcript
                },
            );
        }
        ServerEvent::Error(error) => {
            note(
                EventKind::Error,
                error.error.code_or_fallback().to_owned(),
                error.error.message_or_fallback().to_owned(),
            );
        }
    }
}

/// Mono floats as the wire's PCM16, as base64.
#[must_use]
pub fn pcm16_base64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // a sample scaled to i16, as the wire writes it
        let value = (clamped * 32_767.0).round() as i16;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    BASE64.encode(bytes)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::api::realtime::ErrorBody;

    #[test]
    fn test_should_format_the_wall_clock_as_hh_mm_ss() {
        // 1970-01-01T00:00:00Z in UTC, and the same instant east and west.
        assert_eq!(wall_clock(0, 0), "00:00:00");
        assert_eq!(wall_clock(0, 8 * 60), "08:00:00");
        assert_eq!(wall_clock(0, -(5 * 60 + 30)), "18:30:00");
        // 2026-12-17T13:08:36Z.
        assert_eq!(wall_clock(1_797_512_916_000, 8 * 60), "21:08:36");
        assert_eq!(wall_clock(1_797_512_916_000, 0), "13:08:36");
    }

    #[test]
    fn test_should_parse_the_zones_offset_from_date() {
        assert_eq!(parse_offset_minutes("+0800"), Some(8 * 60));
        assert_eq!(parse_offset_minutes("-0530"), Some(-(5 * 60 + 30)));
        assert_eq!(parse_offset_minutes("+0000"), Some(0));
        assert_eq!(parse_offset_minutes("0800"), None);
        assert_eq!(parse_offset_minutes("+08"), None);
        assert_eq!(parse_offset_minutes("+08ab"), None);
        assert_eq!(parse_offset_minutes(""), None);
    }

    #[test]
    fn test_should_note_an_error_with_the_webs_fallbacks() {
        assert_eq!(ErrorBody::default().code_or_fallback(), "error");
        assert_eq!(ErrorBody::default().message_or_fallback(), "unknown");
    }

    #[test]
    fn test_should_write_pcm16_little_endian_and_its_base64() {
        assert_eq!(pcm16_base64(&[]), "");
        assert_eq!(pcm16_base64(&[0.0]), "AAA=");
        assert_eq!(pcm16_base64(&[1.0]), "/38=");
        assert_eq!(pcm16_base64(&[-1.0]), "AYA=");
        assert_eq!(pcm16_base64(&[-1.0, 0.5]), "AYAAQA==");
        assert_eq!(pcm16_base64(&[2.0]), pcm16_base64(&[1.0]));
    }

    #[test]
    fn test_should_start_with_the_web_studios_instructions() {
        assert!(
            DEFAULT_INSTRUCTIONS
                .starts_with("You are a concise, natural real-time voice assistant")
        );
    }
}
