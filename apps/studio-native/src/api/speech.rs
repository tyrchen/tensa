//! Speech and hearing: `/v1/audio/speech` (`VoxCPM` and `IndexTTS`) and
//! `/v1/audio/transcriptions` with `/v1/audio/transcribe/dual` (Cohere
//! Transcribe), plus the history of what they made.

use std::{future::Future, pin::Pin};

use base64::Engine;
use futures_util::StreamExt;
use nsh_core::prelude::{HttpRequest, HttpResponse, background, engine_context, fetch};
use serde::{Deserialize, Serialize};

use super::{
    client::{self, ApiError, ApiResult},
    encode_path,
    multipart::{Multipart, audio_content_type},
    sse::StreamRequest,
};
use crate::store;

/// The TTS engines the server serves, by model id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TtsEngine {
    /// `VoxCPM2`: fast, a voice from a preset or a reference clip.
    #[default]
    VoxCpm,
    /// `Fun-CosyVoice 3.0`: native 24 kHz bi-streaming, zero-shot / cross-lingual / instruct.
    CosyVoice3,
    /// `IndexTTS` 2.5: expressive, a voice from a reference clip.
    IndexTts,
}

impl TtsEngine {
    /// Every engine, as the settings list them.
    pub const ALL: [TtsEngine; 3] = [
        TtsEngine::VoxCpm,
        TtsEngine::CosyVoice3,
        TtsEngine::IndexTts,
    ];

    /// The model id a request names: the first model the server lists with
    /// the `tts` capability matching this engine's family or id, or the usual
    /// id when it lists none.
    #[must_use]
    pub fn id(self) -> String {
        crate::store::runtime().with(|runtime| {
            runtime
                .models
                .iter()
                .find(|model| {
                    if !model
                        .descriptor
                        .capabilities
                        .iter()
                        .any(|capability| capability == "tts")
                    {
                        return false;
                    }
                    let id_lc = model.descriptor.id.to_ascii_lowercase();
                    let is_index =
                        model.descriptor.family == "index-tts" || id_lc.contains("indextts");
                    let is_cv3 =
                        model.descriptor.family == "cosyvoice3" || id_lc.contains("cosyvoice");
                    match self {
                        TtsEngine::IndexTts => is_index,
                        TtsEngine::CosyVoice3 => is_cv3,
                        TtsEngine::VoxCpm => !is_index && !is_cv3,
                    }
                })
                .map_or_else(
                    || self.default_id().to_owned(),
                    |model| model.descriptor.id.clone(),
                )
        })
    }

    /// The model id a request names when the server lists none.
    #[must_use]
    pub fn default_id(self) -> &'static str {
        match self {
            TtsEngine::VoxCpm => "voxcpm2-8bit",
            TtsEngine::CosyVoice3 => "cosyvoice3-8bit",
            TtsEngine::IndexTts => "indextts-2.5",
        }
    }

    /// The word the settings show.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            TtsEngine::VoxCpm => "VoxCPM2",
            TtsEngine::CosyVoice3 => "CosyVoice3",
            TtsEngine::IndexTts => "IndexTTS-2.5",
        }
    }
}

/// The body of `POST /v1/audio/speech`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeechRequest {
    /// The engine's model id.
    pub model: String,
    /// What to say.
    pub input: String,
    /// The voice (a saved clone's name, or an `.itts_voice` profile).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// A built-in `VoxCPM` voice-design preset's id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// How to say it, in words (`warm radio host`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruct: Option<String>,
    /// The speaking rate.
    pub speed: f32,
    /// Pitch shift in semitones (`-6.0..=+6.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pitch_semitones: Option<f32>,
    /// Whether the pitch is kept when the rate is not 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserve_pitch: Option<bool>,
    /// The CFM guidance scale (`0.5..=6.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cfg_value: Option<f32>,
    /// The CFM ODE steps (`1..=50`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_timesteps: Option<usize>,
    /// The sampling temperature.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Streaming chunk patches (`1..=8`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_chunk_patches: Option<usize>,
    /// The most audio patches per chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    /// The weighted length of a chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_max_units: Option<usize>,
    /// Whether punctuation splits the text into chunks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_chunk: Option<bool>,
    /// Whether CFG-Zero* projection scaling is on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub use_cfg_zero_star: Option<bool>,
    /// Whether silence is trimmed from a reference clip.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trim_silence_vad: Option<bool>,
    /// A reference clip to clone the voice from, as base64.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_audio_base64: Option<String>,
    /// The language (`en`, `zh`), for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// The emotion vector (`happy:0.6,calm:0.2`), for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emo: Option<String>,
    /// The 8-class emotion vector (`happy, angry, sad, afraid, disgusted,
    /// melancholic, surprised, calm`), for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emo_vector: Option<[f32; 8]>,
    /// A clip whose emotion the voice copies, for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emo_audio_base64: Option<String>,
    /// How strongly the emotion vector applies (`0.0..=2.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emo_alpha: Option<f32>,
    /// The top-k of the language model, for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// The pause between paragraphs, in milliseconds, for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paragraph_pause_ms: Option<u32>,
    /// The sample rate (`22050` or `48000`), for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    /// Whether the voice carries over between sentences, for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub continuity: Option<bool>,
    /// Whether the language model samples greedily, for `IndexTTS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub greedy: Option<bool>,
    /// A seed for a reproducible clip.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Whether the answer streams its PCM as it is made (the web Studio's
    /// `stream`), always sent.
    pub stream: bool,
    /// What the answer holds (`wav`, or `pcm` when streaming), always sent.
    pub response_format: String,
    /// Whether the server keeps the clip as an artifact (what plays it later).
    pub save_artifact: bool,
}

/// A built-in `VoxCPM` voice-design preset (`GET /v1/audio/voices`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoicePreset {
    /// Its id, as a request names it.
    pub id: String,
    /// The name shown.
    pub label: String,
    /// Its group.
    #[serde(default)]
    pub category: String,
    /// How it sounds, in words.
    #[serde(default)]
    pub instruct: String,
    /// What it is good at saying.
    #[serde(default)]
    pub sample_text: String,
    /// The name in Chinese, when the server names one.
    #[serde(default)]
    pub label_zh: Option<String>,
    /// Its group in Chinese, when the server names one.
    #[serde(default)]
    pub category_zh: Option<String>,
    /// What it is good at saying, in Chinese, when the server names one.
    #[serde(default)]
    pub sample_text_zh: Option<String>,
}

/// A cloned voice the server keeps.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedVoice {
    /// Its name, as a request names it.
    pub name: String,
    /// What it is.
    #[serde(default)]
    pub description: Option<String>,
    /// How it sounds, in words.
    #[serde(default)]
    pub instruct: Option<String>,
    /// Whether the server has a reference clip for it.
    #[serde(default)]
    pub has_ref_audio: bool,
    /// Whether the server has a high-fidelity prompt clip for it (the
    /// "Ultimate Cloning" transcript).
    #[serde(default)]
    pub has_prompt_audio: bool,
    /// What the prompt clip says, when it was cloned from one.
    #[serde(default)]
    pub prompt_text: Option<String>,
    /// How long its reference clip is (the server names it `refDurationSecs`).
    #[serde(default, alias = "refDurationSecs")]
    pub duration_secs: Option<f64>,
}

/// An `IndexTTS` voice the server serves.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexTtsVoice {
    /// Its id, as a request names it.
    pub id: String,
    /// How long its reference clip is.
    #[serde(default)]
    pub duration_secs: Option<f64>,
}

/// The voices the server has: built-in presets, saved clones and `IndexTTS`
/// voices (`GET /v1/audio/voices`).
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Voices {
    /// The built-in `VoxCPM` voice-design presets.
    pub presets: Vec<VoicePreset>,
    /// The cloned voices saved on the server.
    pub voices: Vec<SavedVoice>,
    /// The `IndexTTS` voices.
    pub indextts_voices: Vec<IndexTtsVoice>,
}

/// How a transcription writes: every word as said, or without the fillers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TranscriptStyle {
    /// Every word, fillers and all.
    #[default]
    Verbatim,
    /// Without the fillers and false starts.
    Clean,
}

impl TranscriptStyle {
    /// Every style, in the order the choice shows them.
    pub const ALL: [TranscriptStyle; 2] = [TranscriptStyle::Verbatim, TranscriptStyle::Clean];

    /// The word the choice shows.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            TranscriptStyle::Verbatim => "Verbatim",
            TranscriptStyle::Clean => "Clean",
        }
    }

    /// What the request names it by.
    #[must_use]
    pub fn mode(self) -> &'static str {
        match self {
            TranscriptStyle::Verbatim => "verbatim",
            TranscriptStyle::Clean => "clean",
        }
    }
}

/// What `/v1/audio/speech` answered: the audio, and what the server kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Synthesized {
    /// The audio bytes (`audio/wav` unless asked otherwise).
    pub bytes: Vec<u8>,
    /// The artifact the server saved the clip as, when it did.
    pub artifact_id: Option<String>,
    /// The sample rate, from the headers.
    pub sample_rate: Option<u32>,
    /// How long the audio is, from the headers.
    pub duration_ms: Option<u64>,
    /// How long the synthesis took, from the headers.
    pub elapsed_ms: Option<u64>,
}

/// A word and when it was said.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WordTimestamp {
    /// The word.
    pub text: String,
    /// When it began, in seconds.
    pub start: f64,
    /// When it ended, in seconds.
    pub end: f64,
}

/// What a transcription cost (`snake_case` as the server writes it, camelCase
/// as some clients read it).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TranscriptMetrics {
    /// How long the audio is.
    #[serde(alias = "audioDurationS")]
    pub audio_duration_s: Option<f64>,
    /// The encoder's time.
    #[serde(alias = "encoderMs")]
    pub encoder_ms: Option<f64>,
    /// The decoder's time.
    #[serde(alias = "decoderMs")]
    pub decoder_ms: Option<f64>,
    /// The alignment's time.
    #[serde(alias = "alignMs")]
    pub align_ms: Option<f64>,
    /// Everything's time.
    #[serde(alias = "totalMs")]
    pub total_ms: Option<f64>,
    /// The audio's length over the time taken (over 1: faster than real time).
    #[serde(alias = "realtimeFactor")]
    pub realtime_factor: Option<f64>,
    /// How fast the decoder worked, in tokens a second.
    #[serde(alias = "decodeTokS")]
    pub decode_tok_s: Option<f64>,
}

impl TranscriptMetrics {
    /// The telemetry the web Studio shows, each as it words it: `50.0×
    /// realtime`, `enc 20ms`, `dec 10ms (40 tok/s)`, `align 5ms`, `total
    /// 38ms`; nothing for what the server did not say.
    #[must_use]
    pub fn telemetry(self) -> Vec<String> {
        let mut parts = Vec::new();
        if let Some(factor) = self.realtime_factor {
            parts.push(format!("{factor:.1}× real time"));
        }
        if let Some(ms) = self.encoder_ms {
            parts.push(format!("enc {}ms", whole(ms)));
        }
        if let Some(ms) = self.decoder_ms {
            parts.push(match self.decode_tok_s {
                Some(tokens) => format!("dec {}ms ({} tok/s)", whole(ms), whole(tokens)),
                None => format!("dec {}ms", whole(ms)),
            });
        }
        if let Some(ms) = self.align_ms {
            parts.push(format!("align {}ms", whole(ms)));
        }
        if let Some(ms) = self.total_ms {
            parts.push(format!("total {}ms", whole(ms)));
        }
        parts
    }
}

/// `v` as a whole number, as the web's `toFixed(0)` words it: a half rounds
/// up, where Rust's formatting rounds to even.
fn whole(v: f64) -> u64 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // a non-negative, small count
    {
        (v.max(0.0) + 0.5).floor() as u64
    }
}

/// A transcription as the server gave it: read into `result`, and kept
/// whole in `raw` for the JSON export, which the web Studio makes of the
/// server's own JSON (so a field this client does not read is not lost).
#[derive(Debug, Clone, PartialEq)]
pub struct Served<T> {
    /// The result, as far as this client reads it.
    pub result: T,
    /// The server's JSON of the result.
    pub raw: serde_json::Value,
}

/// Reads `text` as `T` served whole: the JSON itself, or the `result` it
/// wraps (as the history keeps a dual or align read).
fn served<T: serde::de::DeserializeOwned>(text: &str) -> ApiResult<Served<T>> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|error| ApiError::Decode(error.to_string()))?;
    let raw = value.get("result").cloned().unwrap_or(value);
    let result =
        serde_json::from_value(raw.clone()).map_err(|error| ApiError::Decode(error.to_string()))?;
    Ok(Served { result, raw })
}

/// `POST /v1/audio/transcriptions` as `verbose_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Transcript {
    /// What was said.
    pub text: String,
    /// The language heard.
    #[serde(default)]
    pub language: Option<String>,
    /// How long the audio is, in seconds.
    #[serde(default)]
    pub duration: Option<f64>,
    /// The words with their times.
    #[serde(default)]
    pub words: Vec<WordTimestamp>,
    /// What it cost.
    #[serde(default)]
    pub metrics: Option<TranscriptMetrics>,
}

/// A filler (`um`, `uh`) the dual transcription left out of the clean text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FillerSpan {
    /// The filler.
    pub text: String,
    /// When it began, in seconds.
    #[serde(default)]
    pub start: Option<f64>,
    /// When it ended, in seconds.
    #[serde(default)]
    pub end: Option<f64>,
}

/// `POST /v1/audio/transcribe/dual`: the words as said, and as written.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DualTranscript {
    /// Every word and filler as said.
    pub verbatim: String,
    /// The text without the fillers.
    pub clean: String,
    /// The words with their times.
    pub words: Vec<WordTimestamp>,
    /// The fillers, with their times.
    pub fillers: Vec<FillerSpan>,
    /// The word-by-word comparison of the two texts.
    pub diff: Vec<DiffSegment>,
    /// Why the two texts may not line up, when they may not.
    pub alignment_warning: Option<String>,
    /// What it cost.
    pub metrics: Option<TranscriptMetrics>,
}

/// One piece of the comparison between the said and the written text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSegment {
    /// What became of it: `keep`, `removed` or `inserted`.
    #[serde(default)]
    pub kind: String,
    /// The text.
    #[serde(default)]
    pub text: String,
    /// When it began, for a kept or removed word the timestamps placed.
    #[serde(default)]
    pub start: Option<f64>,
    /// When it ended.
    #[serde(default)]
    pub end: Option<f64>,
}

/// `POST /v1/audio/align`: the reference text placed on the audio.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AlignResult {
    /// The reference text.
    pub text: String,
    /// The words with their times.
    pub words: Vec<WordTimestamp>,
    /// The words that could not be placed.
    pub unaligned_words: Vec<String>,
    /// Why the alignment may not be trusted, when it may not.
    pub alignment_warning: Option<String>,
    /// What it cost.
    pub metrics: Option<TranscriptMetrics>,
}

/// One entry of `GET /v1/history`: something a model made and the server kept.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryEntry {
    /// The artifact's id.
    pub id: String,
    /// What made it (`tts`, `music`, `video`, `svg`).
    #[serde(default)]
    pub capability: String,
    /// The model.
    #[serde(default)]
    pub model_id: String,
    /// The file's type.
    #[serde(default)]
    pub mime_type: String,
    /// The file's extension.
    #[serde(default)]
    pub extension: String,
    /// The file's size.
    #[serde(default)]
    pub size_bytes: u64,
    /// Its title (the prompt's start).
    #[serde(default)]
    pub title: String,
    /// When it was made, in Unix seconds.
    #[serde(default)]
    pub created_at_unix_s: u64,
    /// What the model wrote down about it (a video's size, seed and stages).
    #[serde(default)]
    pub metadata: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct HistoryResponse {
    #[serde(default)]
    items: Vec<HistoryEntry>,
}

/// The URL an artifact is served at; the audio players take it.
#[must_use]
pub fn artifact_url(id: &str) -> String {
    store::url(&format!("/v1/artifacts/{}", encode_path(id)))
}

/// Says `request` with the engine it names.
///
/// # Errors
///
/// [`ApiError::Network`] when the server cannot be reached, [`ApiError::Http`]
/// when it refuses (the model is not available), [`ApiError::Decode`] never,
/// as the audio is bytes.
pub async fn synthesize(request: &SpeechRequest) -> ApiResult<Synthesized> {
    let body = serde_json::to_vec(request).map_err(|error| ApiError::Encode(error.to_string()))?;
    let response = send(client::request("POST", "/v1/audio/speech").body(body)).await?;
    let header = |name: &str| response.header(name);
    let number = |name: &str| header(name).and_then(|value| value.parse::<u64>().ok());
    Ok(Synthesized {
        artifact_id: header("x-tensa-artifact-id").map(str::to_owned),
        sample_rate: header("x-audio-sample-rate").and_then(|value| value.parse::<u32>().ok()),
        duration_ms: number("x-tensa-duration-ms"),
        elapsed_ms: number("x-tensa-elapsed-ms"),
        bytes: response.body,
    })
}

/// The voices the server has: built-in presets, saved clones and `IndexTTS`
/// voices.
///
/// # Errors
///
/// As [`synthesize`].
pub async fn voices() -> ApiResult<Voices> {
    decode(&send(client::request("GET", "/v1/audio/voices")).await?)
}

/// Transcribes an audio file (`verbose_json`, with word times) in `style`.
///
/// # Errors
///
/// As [`synthesize`], and [`ApiError::Decode`] when the answer is not a
/// transcription.
pub async fn transcribe(
    file_name: &str,
    bytes: &[u8],
    language: Option<&str>,
    style: TranscriptStyle,
) -> ApiResult<Served<Transcript>> {
    let mut form = Multipart::new()
        .file("file", file_name, audio_content_type(file_name), bytes)
        .field("timestamps", "true")
        .field("response_format", "verbose_json")
        .field("mode", style.mode());
    if let Some(language) = language.filter(|language| !language.is_empty()) {
        form = form.field("language", language);
    }
    served(&send(formed("/v1/audio/transcriptions", form)).await?.text())
}

/// Places a reference script on an audio file (`POST /v1/audio/align`): the
/// words' times without decoding.
///
/// # Errors
///
/// As [`transcribe`].
pub async fn align(
    file_name: &str,
    bytes: &[u8],
    script: &str,
    language: Option<&str>,
) -> ApiResult<Served<AlignResult>> {
    let mut form = Multipart::new()
        .file("file", file_name, audio_content_type(file_name), bytes)
        .field("text", script);
    if let Some(language) = language.filter(|language| !language.is_empty()) {
        form = form.field("language", language);
    }
    served(&send(formed("/v1/audio/align", form)).await?.text())
}

/// Transcribes an audio file twice at once: as said and as written.
///
/// # Errors
///
/// As [`transcribe`].
pub async fn transcribe_dual(
    file_name: &str,
    bytes: &[u8],
    language: Option<&str>,
) -> ApiResult<Served<DualTranscript>> {
    let mut form = Multipart::new()
        .file("file", file_name, audio_content_type(file_name), bytes)
        .field("timestamps", "true");
    if let Some(language) = language.filter(|language| !language.is_empty()) {
        form = form.field("language", language);
    }
    // The server names the result under `result` in its history entry; the
    // answer itself is the result, with a `kind`.
    served(
        &send(formed("/v1/audio/transcribe/dual", form))
            .await?
            .text(),
    )
}

/// What the server kept of a capability's work, newest first.
///
/// # Errors
///
/// As [`synthesize`].
pub async fn history(capability: &str, limit: usize) -> ApiResult<Vec<HistoryEntry>> {
    let path = format!(
        "/v1/history?capability={}&limit={limit}",
        encode_path(capability)
    );
    decode::<HistoryResponse>(&send(client::request("GET", &path)).await?)
        .map(|response| response.items)
}

/// An artifact's bytes, to save them somewhere.
///
/// # Errors
///
/// As [`synthesize`].
pub async fn artifact(id: &str) -> ApiResult<Vec<u8>> {
    let path = format!("/v1/artifacts/{}", encode_path(id));
    Ok(send(client::request("GET", &path)).await?.body)
}

/// `GET /v1/artifacts/{id}/meta`: what the server wrote down with one artifact.
///
/// # Errors
///
/// As [`health`].
pub async fn artifact_meta(id: &str) -> ApiResult<HistoryEntry> {
    client::get(&format!("/v1/artifacts/{}/meta", encode_path(id))).await
}

/// Deletes an artifact (and its history entry).
///
/// # Errors
///
/// As [`synthesize`]; a `404` counts as done.
pub async fn delete_artifact(id: &str) -> ApiResult<()> {
    let request = HttpRequest::new("DELETE", artifact_url(id));
    let request = store::auth_headers()
        .into_iter()
        .fold(request, |request, (name, value)| {
            request.header(name, value)
        });
    match fetch(request).await.map_err(ApiError::Network) {
        Ok(response) if response.ok() || response.status() == 404 => Ok(()),
        Ok(response) => Err(ApiError::Http {
            status: response.status(),
            body: response.text().chars().take(500).collect(),
        }),
        Err(error) => Err(error),
    }
}

fn formed(path: &str, form: Multipart) -> HttpRequest {
    let (content_type, body) = form.finish();
    let mut request = HttpRequest::post(store::url(path), body);
    for (name, value) in store::auth_headers() {
        if !name.eq_ignore_ascii_case("content-type") {
            request = request.header(name, value);
        }
    }
    request.header("Content-Type", content_type)
}

async fn send(request: HttpRequest) -> ApiResult<nsh_core::prelude::HttpResponse> {
    let response = fetch(request).await.map_err(ApiError::Network)?;
    if response.ok() {
        return Ok(response);
    }
    let body: String = response.text().chars().take(500).collect();
    Err(ApiError::Http {
        status: response.status(),
        body,
    })
}

fn decode<T: serde::de::DeserializeOwned>(response: &HttpResponse) -> ApiResult<T> {
    serde_json::from_slice(&response.body).map_err(|error| ApiError::Decode(error.to_string()))
}

/// `bytes` as the base64 the speech request takes a reference clip in.
#[must_use]
pub fn base64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_write_the_speech_request_without_what_is_absent() {
        let request = SpeechRequest {
            model: "voxcpm2-8bit".to_owned(),
            input: "Hi".to_owned(),
            voice: None,
            preset: Some("warm-host".to_owned()),
            instruct: Some("warm".to_owned()),
            speed: 1.0,
            pitch_semitones: Some(-2.0),
            preserve_pitch: Some(true),
            cfg_value: Some(2.0),
            inference_timesteps: Some(15),
            temperature: None,
            stream_chunk_patches: None,
            max_tokens: None,
            chunk_max_units: None,
            auto_chunk: Some(true),
            use_cfg_zero_star: Some(true),
            trim_silence_vad: Some(true),
            ref_audio_base64: None,
            language: None,
            emo: None,
            emo_vector: None,
            emo_audio_base64: None,
            emo_alpha: None,
            top_k: None,
            paragraph_pause_ms: None,
            sample_rate: None,
            continuity: None,
            greedy: None,
            seed: None,
            stream: false,
            response_format: "wav".to_owned(),
            save_artifact: true,
        };
        let json = serde_json::to_string(&request).unwrap();
        assert!(json.contains("\"instruct\":\"warm\""));
        assert!(json.contains("\"preset\":\"warm-host\""));
        assert!(json.contains("\"pitchSemitones\":-2.0"));
        assert!(json.contains("\"inferenceTimesteps\":15"));
        assert!(json.contains("\"cfgValue\":2.0"));
        // The web Studio's wire contract: `stream` and `responseFormat` are
        // always sent.
        assert!(json.contains("\"stream\":false"));
        assert!(json.contains("\"responseFormat\":\"wav\""));
        assert!(!json.contains("voice"));
        assert!(!json.contains("refAudioBase64"));
        assert!(!json.contains("temperature"));
        assert!(json.contains("\"saveArtifact\":true"));
    }

    #[test]
    fn test_should_read_the_serve_metrics_and_the_voice_lists() {
        let metrics: TranscriptMetrics = serde_json::from_str(
            r#"{"audio_duration_s":3.4,"encoder_ms":20.0,"align_ms":5.0,"total_ms":38.2,"realtime_factor":89.0}"#,
        )
        .unwrap();
        assert_eq!(metrics.audio_duration_s, Some(3.4));
        assert_eq!(metrics.align_ms, Some(5.0));
        let camel: TranscriptMetrics =
            serde_json::from_str(r#"{"audioDurationS":1.5,"totalMs":10.0}"#).unwrap();
        assert_eq!(camel.audio_duration_s, Some(1.5));
        assert_eq!(camel.total_ms, Some(10.0));
        let dual: DualTranscript = serde_json::from_str(
            r#"{"verbatim":"um hi","clean":"hi","alignment_warning":"bad","metrics":{"total_ms":4.0}}"#,
        )
        .unwrap();
        assert_eq!(dual.alignment_warning.as_deref(), Some("bad"));
        assert_eq!(dual.metrics.and_then(|m| m.total_ms), Some(4.0));
        let voices: Voices = serde_json::from_str(
            r#"{"presets":[{"id":"p","label":"Preset","instruct":"warm"}],"voices":[{"name":"mine","hasRefAudio":true}],"indexttsVoices":[{"id":"v1","durationSecs":2.0}]}"#,
        )
        .unwrap();
        assert_eq!(voices.presets.len(), 1);
        assert_eq!(voices.voices[0].name, "mine");
        assert_eq!(voices.indextts_voices[0].id, "v1");
    }

    #[test]
    fn test_should_read_a_dual_transcript_with_or_without_its_wrapper() {
        let plain = r#"{"verbatim":"um hi","clean":"hi","words":[],"fillers":[{"text":"um","start":0.0,"end":0.3}]}"#;
        let read: Served<DualTranscript> = served(plain).unwrap();
        assert_eq!(read.result.clean, "hi");
        assert_eq!(read.result.fillers.len(), 1);
        assert_eq!(
            read.raw,
            serde_json::from_str::<serde_json::Value>(plain).unwrap()
        );
        let wrapped = r#"{"kind":"dual","result":{"verbatim":"um hi","clean":"hi","extra":1}}"#;
        let read: Served<DualTranscript> = served(wrapped).unwrap();
        assert_eq!(read.result.verbatim, "um hi");
        // The export is the wrapped result, as the web Studio's is.
        assert_eq!(read.raw["extra"], 1);
        assert!(read.raw.get("kind").is_none());
        assert!(served::<DualTranscript>(r#"{"kind":"align","result":"nope"}"#).is_err());
    }

    #[test]
    fn test_should_word_the_telemetry_as_the_web_studio_does() {
        let metrics: TranscriptMetrics = serde_json::from_str(
            r#"{"realtime_factor":50.04,"encoder_ms":20.4,"decoder_ms":10.5,"decode_tok_s":41.2,"align_ms":5.0,"total_ms":38.9}"#,
        )
        .unwrap();
        assert_eq!(
            metrics.telemetry(),
            [
                "50.0× real time",
                "enc 20ms",
                "dec 11ms (41 tok/s)",
                "align 5ms",
                "total 39ms",
            ]
        );
        let camel: TranscriptMetrics = serde_json::from_str(r#"{"decodeTokS":40.0}"#).unwrap();
        assert_eq!(camel.decode_tok_s, Some(40.0));
        assert_eq!(
            TranscriptMetrics::default().telemetry(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn test_should_read_the_done_line_with_what_it_cost() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let mut started = false;
        let mut first = None;
        let chunk = r#"{"event":"chunk","pcmBase64":"AAAA","sampleRate":22050,"utteranceIndex":1,"totalUtterances":2,"text":"Hi","elapsedSecs":0.4567}"#;
        let done = r#"{"event":"done","url":"http://x/v1/artifacts/a1","durationMs":1500,"elapsedMs":2875.4,"sampleRate":22050}"#;
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                assert!(handle_indextts_line(chunk, &tx, &mut started, &mut first).await);
                assert!(handle_indextts_line(done, &tx, &mut started, &mut first).await);
            });
        assert!(matches!(
            rx.try_recv().unwrap(),
            StreamItem::Started {
                sample_rate: 22_050,
                ..
            }
        ));
        assert!(matches!(
            rx.try_recv().unwrap(),
            StreamItem::Utterance {
                index: 1,
                total: 2,
                ..
            }
        ));
        assert!(matches!(rx.try_recv().unwrap(), StreamItem::Chunk(_)));
        let StreamItem::Done {
            url,
            duration_ms,
            elapsed_ms,
            sample_rate,
            first_segment_ms,
        } = rx.try_recv().unwrap()
        else {
            panic!("expected the done event");
        };
        assert_eq!(url.as_deref(), Some("http://x/v1/artifacts/a1"));
        assert_eq!(duration_ms, Some(1500));
        assert_eq!(elapsed_ms, Some(2875));
        assert_eq!(sample_rate, Some(22_050));
        assert_eq!(first_segment_ms, Some(457));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn test_should_word_an_annotation_failure_as_the_web_studio_does() {
        let plain = annotate_error(&ApiError::Http {
            status: 500,
            body: "{}".to_owned(),
        });
        assert_eq!(
            plain,
            "Annotation failed (500). Set DEEPSEEK_API_KEY on server or enter key below."
        );
        let own = annotate_error(&ApiError::Http {
            status: 400,
            body: r#"{"error":"DEEPSEEK_API_KEY missing"}"#.to_owned(),
        });
        assert_eq!(own, "DEEPSEEK_API_KEY missing");
        assert!(
            annotate_error(&ApiError::Decode("no script".to_owned())).contains("no script"),
            "other errors keep their words"
        );
    }
}

/// One thing a streaming synthesis sends: its headers before the audio, then
/// the audio as it is made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamItem {
    /// The headers of the answer: the sample rate and what the server kept.
    Started {
        /// The sample rate of the PCM that follows.
        sample_rate: u32,
        /// The artifact the server kept the clip as, when it did.
        artifact_id: Option<String>,
        /// How long the audio is, when the header says.
        duration_ms: Option<u64>,
        /// How long the synthesis took, when the header says.
        elapsed_ms: Option<u64>,
    },
    /// A piece of the clip: mono signed 16-bit little-endian PCM.
    Chunk(Vec<u8>),
    /// A sentence of a streaming `IndexTTS` synthesis: which of how many,
    /// and what it says.
    Utterance {
        /// Which sentence (from 1).
        index: usize,
        /// How many there are.
        total: usize,
        /// What it says.
        text: String,
    },
    /// The `IndexTTS` stream's `done`: the clip the server kept, and what
    /// the synthesis cost.
    Done {
        /// Where the server keeps the clip, when it says.
        url: Option<String>,
        /// How long the audio is.
        duration_ms: Option<u64>,
        /// How long the synthesis took, all told.
        elapsed_ms: Option<u64>,
        /// The rate the audio was made at.
        sample_rate: Option<u32>,
        /// How long the first segment took to arrive, from the first chunk.
        first_segment_ms: Option<u64>,
    },
    /// Why the synthesis failed.
    Failed(String),
}

/// What a synthesis stream sends before it is read: the answer's head, then
/// its body in pieces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BytePiece {
    /// The status and the headers (names lower-cased), before any of the body.
    Head {
        /// The HTTP status.
        status: u16,
        /// The headers, in order.
        headers: Vec<(String, String)>,
    },
    /// A piece of the body, as it arrived.
    Body(Vec<u8>),
}

/// Where a byte stream's pieces arrive; `Err` is a failure, and the stream
/// ends after it. Dropping the receiver ends the request.
pub type ByteRx = tokio::sync::mpsc::Receiver<Result<BytePiece, String>>;

/// Opens a request's answer as a stream of bytes, off the engine thread.
pub trait ByteSource: Send + Sync + 'static {
    /// Opens `request`; a failure to reach the server is the stream's one
    /// `Err`.
    fn open(&self, request: StreamRequest) -> ByteRx;
}

/// A byte source, shared.
pub type SharedByteSource = std::sync::Arc<dyn ByteSource>;

/// The source this engine opens synthesis streams through, given by its host
/// (`EngineConfig::context`): a test scripts one. Without one, reqwest serves.
#[derive(Clone)]
pub struct ByteStreams(pub SharedByteSource);

impl std::fmt::Debug for ByteStreams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ByteStreams(..)")
    }
}

/// The source to open a synthesis stream through: the engine's, else
/// reqwest's.
#[must_use]
pub fn byte_source() -> SharedByteSource {
    engine_context::<ByteStreams>().map_or_else(
        || std::sync::Arc::new(ReqwestBytes) as SharedByteSource,
        |streams| streams.0.clone(),
    )
}

/// Reads answer bodies with reqwest, off the engine thread.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReqwestBytes;

impl ByteSource for ReqwestBytes {
    fn open(&self, request: StreamRequest) -> ByteRx {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        background(async move {
            let client = match reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .build()
            {
                Ok(client) => client,
                Err(error) => {
                    let _ = tx.send(Err(error.to_string())).await;
                    return;
                }
            };
            let mut builder = client.request(
                reqwest::Method::from_bytes(request.method.as_bytes())
                    .unwrap_or(reqwest::Method::POST),
                &request.url,
            );
            for (name, value) in &request.headers {
                builder = builder.header(name, value);
            }
            if let Some(body) = request.body {
                builder = builder.body(body);
            }
            let response = match builder.send().await {
                Ok(response) => response,
                Err(error) => {
                    let _ = tx.send(Err(error.to_string())).await;
                    return;
                }
            };
            let status = response.status().as_u16();
            let headers = response
                .headers()
                .iter()
                .map(|(name, value)| {
                    (
                        name.as_str().to_owned(),
                        value.to_str().unwrap_or_default().to_owned(),
                    )
                })
                .collect();
            if tx
                .send(Ok(BytePiece::Head { status, headers }))
                .await
                .is_err()
            {
                return;
            }
            let mut chunks = response.bytes_stream();
            while let Some(chunk) = chunks.next().await {
                let piece = match chunk {
                    Ok(bytes) => Ok(BytePiece::Body(bytes.to_vec())),
                    Err(error) => Err(error.to_string()),
                };
                if tx.send(piece).await.is_err() {
                    return;
                }
            }
        });
        rx
    }
}

/// The answer's head, and why it failed when it did, as the web Studio words
/// it: the body's `error` when it gave one, else `HTTP {status}`. A good
/// head leaves the body's pieces unread for the caller.
async fn answer_head(pieces: &mut ByteRx) -> Result<Vec<(String, String)>, String> {
    let Some(first) = pieces.recv().await else {
        return Err("the stream ended before its head".to_owned());
    };
    let (status, headers) = match first {
        Ok(BytePiece::Head { status, headers }) => (status, headers),
        Ok(BytePiece::Body(_)) => {
            return Err("the stream sent body before its head".to_owned());
        }
        Err(error) => return Err(error),
    };
    if (200..300).contains(&status) {
        return Ok(headers);
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(piece) = pieces.recv().await {
        match piece {
            Ok(BytePiece::Body(bytes)) => {
                body.extend_from_slice(&bytes);
                body.truncate(4096);
            }
            Ok(BytePiece::Head { .. }) => {}
            Err(_) => break,
        }
    }
    let own = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|value| {
            value
                .get("error")
                .and_then(serde_json::Value::as_str)
                .filter(|error| !error.is_empty())
                .map(str::to_owned)
        });
    Err(own.unwrap_or_else(|| format!("HTTP {status}")))
}

/// A header of the answer's head, by lower-cased name.
fn header_of<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(header, _)| header.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

/// Says `request` with `stream: true`: the answer's headers, then the raw PCM
/// as it is made (`audio/pcm` at the sample rate the headers name). Gives
/// the reader, to run where the engine runs its tasks, and where its items
/// arrive; dropping the receiver ends the request.
pub fn stream_speech(
    request: &SpeechRequest,
) -> (
    Pin<Box<dyn Future<Output = ()> + Send>>,
    tokio::sync::mpsc::Receiver<StreamItem>,
) {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let opened = match serde_json::to_vec(request) {
        Ok(body) => byte_source().open(StreamRequest::post(
            store::url("/v1/audio/speech"),
            store::auth_headers(),
            String::from_utf8_lossy(&body).into_owned(),
        )),
        Err(error) => {
            let _ = tx.try_send(StreamItem::Failed(error.to_string()));
            return (Box::pin(async {}), rx);
        }
    };
    (Box::pin(read_speech(opened, tx)), rx)
}

/// Reads a synthesis's answer into `tx`: the head's headers as `Started`,
/// then each piece of the body as a `Chunk`; a failure as `Failed`, last.
async fn read_speech(mut opened: ByteRx, tx: tokio::sync::mpsc::Sender<StreamItem>) {
    let headers = match answer_head(&mut opened).await {
        Ok(headers) => headers,
        Err(error) => {
            let _ = tx.send(StreamItem::Failed(error)).await;
            return;
        }
    };
    let header = |name: &str| header_of(&headers, name).map(str::to_owned);
    let number = |name: &str| header(name).and_then(|value| value.parse::<u64>().ok());
    let sample_rate = header("x-audio-sample-rate")
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|rate| *rate > 0)
        .unwrap_or(48_000);
    if tx
        .send(StreamItem::Started {
            sample_rate,
            artifact_id: header("x-tensa-artifact-id"),
            duration_ms: number("x-tensa-duration-ms"),
            elapsed_ms: number("x-tensa-elapsed-ms"),
        })
        .await
        .is_err()
    {
        return;
    }
    while let Some(piece) = opened.recv().await {
        let item = match piece {
            Ok(BytePiece::Body(bytes)) => StreamItem::Chunk(bytes),
            Ok(BytePiece::Head { .. }) => continue,
            Err(error) => StreamItem::Failed(error),
        };
        if tx.send(item).await.is_err() {
            return;
        }
    }
}

/// Saves a voice cloned from a reference clip (`POST /v1/audio/voices`).
///
/// # Errors
///
/// As [`synthesize`], and [`ApiError::Decode`] when the server refuses the
/// name or the clip.
pub async fn save_voice(
    name: &str,
    description: Option<&str>,
    instruct: Option<&str>,
    ref_audio_base64: &str,
    prompt_text: Option<&str>,
) -> ApiResult<()> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct SaveVoice<'a> {
        name: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        instruct: Option<&'a str>,
        ref_audio_base64: &'a str,
        /// The same clip as a prompt for continuation, with what it says
        /// ("Ultimate Cloning"): passed when `prompt_text` is.
        #[serde(skip_serializing_if = "Option::is_none")]
        prompt_audio_base64: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        prompt_text: Option<&'a str>,
        trim_silence_vad: bool,
    }
    let prompt_text = prompt_text.filter(|value| !value.trim().is_empty());
    let body = client::json(&SaveVoice {
        name,
        description: description.filter(|value| !value.trim().is_empty()),
        instruct: instruct.filter(|value| !value.trim().is_empty()),
        ref_audio_base64,
        prompt_audio_base64: prompt_text.map(|_| ref_audio_base64),
        prompt_text,
        trim_silence_vad: true,
    })?;
    client::send_ok("POST", "/v1/audio/voices", &body).await
}

/// Deletes a saved voice (`DELETE /v1/audio/voices/{name}`).
///
/// # Errors
///
/// As [`synthesize`]; a `404` counts as done.
pub async fn delete_voice(name: &str) -> ApiResult<()> {
    let path = format!("/v1/audio/voices/{}", encode_path(name));
    let request = client::request("DELETE", &path);
    match fetch(request).await.map_err(ApiError::Network) {
        Ok(response) if response.ok() || response.status() == 404 => Ok(()),
        Ok(response) => Err(ApiError::Http {
            status: response.status(),
            body: response.text().chars().take(500).collect(),
        }),
        Err(error) => Err(error),
    }
}

/// Previews how a long text splits into chunks (`POST /v1/audio/chunk-preview`).
///
/// # Errors
///
/// As [`synthesize`].
pub async fn chunk_preview(text: &str, chunk_max_units: Option<usize>) -> ApiResult<Vec<String>> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Preview<'a> {
        text: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        chunk_max_units: Option<usize>,
    }
    #[derive(Deserialize)]
    struct Chunks {
        #[serde(default)]
        chunks: Vec<String>,
    }
    let body = client::json(&Preview {
        text,
        chunk_max_units,
    })?;
    client::write::<Chunks>("POST", "/v1/audio/chunk-preview", &body)
        .await
        .map(|chunks| chunks.chunks)
}

// --- The voice-recording studio (LoRA dataset) --------------------------------

/// A dataset the recording studio keeps (`GET /v1/audio/datasets`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetSummary {
    /// Its name.
    pub name: String,
    /// What it is for.
    #[serde(default)]
    pub description: Option<String>,
    /// How many clips it holds.
    #[serde(default)]
    pub total_clips: usize,
    /// How many of them are recorded.
    #[serde(default)]
    pub recorded_clips: usize,
    /// How long the recorded clips are, in seconds.
    #[serde(default)]
    pub recorded_duration_secs: f64,
}

/// What a recorded clip measured.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ClipAudioMetrics {
    /// How the inspection graded it (`good`, or what to look at).
    pub quality: String,
    /// How long the recording is.
    pub duration_secs: f64,
    /// Its sample rate.
    pub sample_rate: u32,
    /// Its loudest point, in dBFS.
    pub peak_dbfs: f32,
    /// Its average loudness, in dBFS.
    pub rms_dbfs: f32,
}

/// One clip of a dataset: what to say, and whether it is recorded.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DatasetClip {
    /// Its id.
    pub id: String,
    /// The delivery it is said in (`natural`, `podcast`, `energetic`, `calm`).
    pub style: String,
    /// What it says.
    pub text: String,
    /// Whether its audio is recorded.
    pub recorded: bool,
    /// What the audio measured, once recorded.
    pub metrics: Option<ClipAudioMetrics>,
}

/// A dataset with its clips (`GET /v1/audio/datasets/{name}`).
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DatasetRecord {
    /// Its name.
    pub name: String,
    /// What it is for.
    pub description: Option<String>,
    /// Its clips, in order.
    pub clips: Vec<DatasetClip>,
}

/// What exporting a dataset gave (`POST /v1/audio/datasets/{name}/export`).
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DatasetExport {
    /// Where the exported files went.
    pub export_dir: String,
    /// How many clips were exported.
    pub total_exported: usize,
    /// How many went to the training list.
    pub train_clips: usize,
    /// How many went to the validation list.
    pub val_clips: usize,
}

#[derive(Debug, Deserialize)]
struct DatasetsResponse {
    #[serde(default)]
    datasets: Vec<DatasetSummary>,
}

/// The datasets the recording studio keeps.
///
/// # Errors
///
/// As [`synthesize`].
pub async fn datasets() -> ApiResult<Vec<DatasetSummary>> {
    decode::<DatasetsResponse>(&send(client::request("GET", "/v1/audio/datasets")).await?)
        .map(|response| response.datasets)
}

/// Creates a dataset named `name`, with the 70 curated prompts seeded when
/// `seed_default_prompts` is set, as the web Studio's checkbox asks.
///
/// # Errors
///
/// As [`synthesize`], and [`ApiError::Decode`] when the server refuses the name.
pub async fn create_dataset(
    name: &str,
    description: Option<&str>,
    seed_default_prompts: bool,
) -> ApiResult<()> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Create<'a> {
        name: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<&'a str>,
        seed_default_prompts: bool,
    }
    let body = client::json(&Create {
        name,
        description: description.filter(|value| !value.trim().is_empty()),
        seed_default_prompts,
    })?;
    client::write::<serde_json::Value>("POST", "/v1/audio/datasets", &body)
        .await
        .map(|_| ())
}

/// Deletes a dataset.
///
/// # Errors
///
/// As [`synthesize`]; a `404` counts as done.
pub async fn delete_dataset(name: &str) -> ApiResult<()> {
    let path = format!("/v1/audio/datasets/{}", encode_path(name));
    let request = client::request("DELETE", &path);
    match fetch(request).await.map_err(ApiError::Network) {
        Ok(response) if response.ok() || response.status() == 404 => Ok(()),
        Ok(response) => Err(ApiError::Http {
            status: response.status(),
            body: response.text().chars().take(500).collect(),
        }),
        Err(error) => Err(error),
    }
}

/// A dataset with its clips.
///
/// # Errors
///
/// As [`synthesize`].
pub async fn dataset(name: &str) -> ApiResult<DatasetRecord> {
    let path = format!("/v1/audio/datasets/{}", encode_path(name));
    decode(&send(client::request("GET", &path)).await?)
}

/// Adds prompt clips to a dataset: `text` in the delivery `style`.
///
/// # Errors
///
/// As [`synthesize`].
pub async fn add_dataset_clips(name: &str, style: &str, text: &str) -> ApiResult<()> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Add<'a> {
        style: &'a str,
        text: &'a str,
        auto_split: bool,
    }
    let body = client::json(&Add {
        style,
        text,
        auto_split: true,
    })?;
    let path = format!("/v1/audio/datasets/{}/clips", encode_path(name));
    client::send_ok("POST", &path, &body).await
}

/// Saves a recording as a clip's audio, as base64 WAV.
///
/// # Errors
///
/// As [`synthesize`].
pub async fn save_clip_audio(name: &str, clip_id: &str, wav_base64: &str) -> ApiResult<()> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Save<'a> {
        audio_wav_base64: &'a str,
    }
    let body = client::json(&Save {
        audio_wav_base64: wav_base64,
    })?;
    let path = format!(
        "/v1/audio/datasets/{}/clips/{}/audio",
        encode_path(name),
        encode_path(clip_id)
    );
    client::write::<serde_json::Value>("POST", &path, &body)
        .await
        .map(|_| ())
}

/// Deletes a clip from a dataset.
///
/// # Errors
///
/// As [`synthesize`].
pub async fn delete_dataset_clip(name: &str, clip_id: &str) -> ApiResult<()> {
    let path = format!(
        "/v1/audio/datasets/{}/clips/{}",
        encode_path(name),
        encode_path(clip_id)
    );
    client::send_ok("DELETE", &path, "").await
}

/// Clears a clip's recording and keeps its text, as the web Studio's Clear
/// Take does (`DELETE .../clips/{id}/audio`).
///
/// # Errors
///
/// [`client::ApiError`] when the server refuses.
pub async fn clear_dataset_clip_audio(name: &str, clip_id: &str) -> ApiResult<()> {
    let path = format!(
        "/v1/audio/datasets/{}/clips/{}/audio",
        encode_path(name),
        encode_path(clip_id)
    );
    client::send_ok("DELETE", &path, "").await
}

/// Exports a dataset for training: the clip files and their lists.
///
/// # Errors
///
/// As [`synthesize`], and [`ApiError::Decode`] when the export is refused.
pub async fn export_dataset(name: &str) -> ApiResult<DatasetExport> {
    let path = format!("/v1/audio/datasets/{}/export", encode_path(name));
    client::write::<DatasetExport>("POST", &path, "").await
}

/// The word the web Studio falls back to when the annotation is refused
/// without one of its own.
const ANNOTATE_FAILED: &str =
    "Annotation failed ({status}). Set DEEPSEEK_API_KEY on server or enter key below.";

/// Why an annotation failed, as the web Studio words it: the server's own
/// `error` when it gave one, else its status in the fallback sentence.
#[must_use]
pub fn annotate_error(error: &ApiError) -> String {
    match error {
        ApiError::Http { status, body } => serde_json::from_str::<serde_json::Value>(body)
            .ok()
            .and_then(|value| {
                value
                    .get("error")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| ANNOTATE_FAILED.replace("{status}", &status.to_string())),
        other => other.to_string(),
    }
}

/// Asks the model to annotate `input` as a director's script (emotions,
/// pacing) for `IndexTTS` (`POST /v1/audio/annotate`); `poetry` says the
/// text is verse (it has blank lines), as the web Studio tells it.
///
/// # Errors
///
/// As [`synthesize`], and [`ApiError::Decode`] when the model writes nothing.
pub async fn annotate(input: &str, poetry: bool, api_key: Option<&str>) -> ApiResult<String> {
    #[derive(Serialize)]
    struct Request<'a> {
        input: &'a str,
        poetry: bool,
    }
    #[derive(Deserialize)]
    struct Script {
        #[serde(default)]
        script: Option<String>,
    }
    let body = client::json(&Request { input, poetry })?;
    let mut request = client::request("POST", "/v1/audio/annotate").body(body);
    if let Some(key) = api_key.filter(|key| !key.trim().is_empty()) {
        request = request.header("x-deepseek-api-key", key.trim());
    }
    let response = client::send(request).await?;
    let script: Script = client::decode(&response)?;
    script
        .script
        .ok_or_else(|| ApiError::Decode("the model wrote no script".to_owned()))
}

/// Plays (or stops) a saved voice's reference clip (`/v1/audio/voices/{name}/audio/ref`).
pub fn preview_voice(name: &str) {
    let url = store::url(&format!("/v1/audio/voices/{}/audio/ref", encode_path(name)));
    crate::audio::playback::toggle(&format!("voice-ref-{name}"), &url);
}

/// Says `request` with the server's `IndexTTS` streaming endpoint
/// (`POST /v1/audio/indextts/stream`): NDJSON lines of sentences — each with
/// its PCM as base64 — then a `done` with the clip the server kept. Gives the
/// reader, to run where the engine runs its tasks, and where its items
/// arrive; dropping the receiver ends the request.
pub fn stream_indextts(
    request: &SpeechRequest,
) -> (
    Pin<Box<dyn Future<Output = ()> + Send>>,
    tokio::sync::mpsc::Receiver<StreamItem>,
) {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let opened = match serde_json::to_vec(request) {
        Ok(body) => byte_source().open(StreamRequest::post(
            store::url("/v1/audio/indextts/stream"),
            store::auth_headers(),
            String::from_utf8_lossy(&body).into_owned(),
        )),
        Err(error) => {
            let _ = tx.try_send(StreamItem::Failed(error.to_string()));
            return (Box::pin(async {}), rx);
        }
    };
    (Box::pin(read_indextts(opened, tx)), rx)
}

/// Reads an `IndexTTS` stream's NDJSON lines into `tx`, as
/// [`handle_indextts_line`] reads each; a failure as `Failed`, last.
/// The most one line of an `IndexTTS` stream may hold: its PCM chunks are
/// base64, a few hundred kilobytes at most.
const STREAM_LINE_MAX: usize = 16 * 1024 * 1024;

async fn read_indextts(mut opened: ByteRx, tx: tokio::sync::mpsc::Sender<StreamItem>) {
    if let Err(error) = answer_head(&mut opened).await {
        let _ = tx.send(StreamItem::Failed(error)).await;
        return;
    }
    let mut pending: Vec<u8> = Vec::new();
    let mut started = false;
    let mut first_segment_ms: Option<u64> = None;
    while let Some(piece) = opened.recv().await {
        let bytes = match piece {
            Ok(BytePiece::Body(bytes)) => bytes,
            Ok(BytePiece::Head { .. }) => continue,
            Err(error) => {
                let _ = tx.send(StreamItem::Failed(error)).await;
                return;
            }
        };
        pending.extend_from_slice(&bytes);
        // A line longer than any event: the answer is not NDJSON.
        if pending.len() > STREAM_LINE_MAX {
            let _ = tx
                .send(StreamItem::Failed(
                    "the stream's answer is not a line of JSON".to_owned(),
                ))
                .await;
            return;
        }
        while let Some(at) = pending.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = pending.drain(..=at).collect();
            let line = String::from_utf8_lossy(&line);
            if !handle_indextts_line(line.trim(), &tx, &mut started, &mut first_segment_ms).await {
                return;
            }
        }
    }
    // A last line without its newline still counts.
    if !pending.is_empty() {
        let line = String::from_utf8_lossy(&pending).trim().to_owned();
        pending.clear();
        let _ = handle_indextts_line(&line, &tx, &mut started, &mut first_segment_ms).await;
    }
}

/// A count of milliseconds from a JSON number (whole or fractional), when
/// it is finite and not negative.
fn millis_of(number: f64) -> Option<u64> {
    if !number.is_finite() || number < 0.0 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // finite and non-negative, rounded
    Some(number.round() as u64)
}

/// Reads a `chunk` line: the `Started` it opens the stream with when it is
/// the first (and `started` is set then), which sentence of how many it is,
/// and its PCM.
fn read_chunk(
    value: &serde_json::Value,
    started: &mut bool,
    first_segment_ms: &mut Option<u64>,
) -> (Option<StreamItem>, usize, usize, Vec<u8>) {
    // The first chunk's elapsed time is the time to first audio, as the web
    // Studio reads it.
    if first_segment_ms.is_none() {
        *first_segment_ms = value
            .get("elapsedSecs")
            .and_then(serde_json::Value::as_f64)
            .and_then(|secs| millis_of(secs * 1000.0));
    }
    let count = |key: &str, fallback: u64| {
        value
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(fallback)
    };
    let opening = if *started {
        None
    } else {
        *started = true;
        Some(StreamItem::Started {
            sample_rate: u32::try_from(count("sampleRate", 22_050))
                .ok()
                .filter(|rate| *rate > 0)
                .unwrap_or(22_050),
            artifact_id: None,
            duration_ms: None,
            elapsed_ms: None,
        })
    };
    let pcm = base64::engine::general_purpose::STANDARD
        .decode(
            value
                .get("pcmBase64")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default(),
        )
        .unwrap_or_default();
    (
        opening,
        usize::try_from(count("utteranceIndex", 0)).unwrap_or(0),
        usize::try_from(count("totalUtterances", 0)).unwrap_or(0),
        pcm,
    )
}

/// Handles one NDJSON line of the `IndexTTS` stream; `false` ends the read
/// (the receiver is gone, or the line said the synthesis failed). The first
/// chunk's `elapsedSecs` is kept as `first_segment_ms`.
async fn handle_indextts_line(
    line: &str,
    tx: &tokio::sync::mpsc::Sender<StreamItem>,
    started: &mut bool,
    first_segment_ms: &mut Option<u64>,
) -> bool {
    if line.is_empty() {
        return true;
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
        return true;
    };
    let text_of = |key: &str| {
        value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    let number_of = |key: &str| {
        value
            .get(key)
            .and_then(serde_json::Value::as_f64)
            .and_then(millis_of)
    };
    match value.get("event").and_then(serde_json::Value::as_str) {
        Some("chunk") => {
            let (opening, index, total, pcm) = read_chunk(&value, started, first_segment_ms);
            if let Some(opening) = opening
                && tx.send(opening).await.is_err()
            {
                return false;
            }
            let sentence = text_of("text");
            if tx
                .send(StreamItem::Utterance {
                    index,
                    total,
                    text: sentence,
                })
                .await
                .is_err()
            {
                return false;
            }
            tx.send(StreamItem::Chunk(pcm)).await.is_ok()
        }
        Some("done") => {
            let sample_rate = value
                .get("sampleRate")
                .and_then(serde_json::Value::as_u64)
                .and_then(|rate| u32::try_from(rate).ok());
            tx.send(StreamItem::Done {
                url: value
                    .get("url")
                    .and_then(serde_json::Value::as_str)
                    .filter(|url| !url.is_empty())
                    .map(str::to_owned),
                duration_ms: number_of("durationMs"),
                elapsed_ms: number_of("elapsedMs"),
                sample_rate,
                first_segment_ms: *first_segment_ms,
            })
            .await
            .is_ok()
        }
        Some("error") => {
            let _ = tx.send(StreamItem::Failed(text_of("error"))).await;
            false
        }
        _ => true,
    }
}
