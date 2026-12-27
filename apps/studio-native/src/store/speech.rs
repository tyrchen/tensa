//! Speech synthesis: what to say and how, the voices the server has, the clips
//! made (the server's history of them, and the latest), and playing them.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use nsh_core::{
    file_dialog::{FileFilter, SaveDialog},
    prelude::*,
};

use crate::{
    api::{
        self,
        speech::{
            HistoryEntry, SpeechRequest, StreamItem, TtsEngine, Voices, artifact_url, base64,
        },
    },
    audio::{decode::to_wav, output::PcmPlayer, playback},
    store::media as runner,
};

/// A tab of the Speech page, as the web Studio's sub-navigation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stage {
    /// Text to Speech.
    #[default]
    Speak,
    /// Voice Cloning.
    Clone,
    /// `LoRA` Recording Studio.
    Record,
}

/// The Speech page's tab.
#[must_use]
pub fn stage() -> Signal<Stage> {
    global()
}

/// Sets one of the 8 emotion sliders (`0..=1`).
pub fn set_emotion(index: usize, value: f32) {
    update(move |state| {
        if let Some(slot) = state.emo_vector.get_mut(index) {
            *slot = value.clamp(0.0, 1.0);
        }
    });
}

/// Puts every emotion slider back to zero, and the alpha back to 1, as the
/// web Studio's Reset does.
pub fn reset_emotions() {
    update(|state| {
        state.emo_vector = [0.0; 8];
        "1.00".clone_into(&mut state.emo_alpha);
    });
}

/// Two sample texts to start from, as the web Studio offers.
pub const SAMPLE_TEXTS: [(&str, &str); 2] = [
    (
        "Tech Podcast",
        "Welcome back to Tensa Local Audio. Today we are running VoxCPM2 completely locally on \
         GPU with real-time 48 kHz streaming synthesis and zero cloud latency.",
    ),
    (
        "中英混读示例",
        "大家好，欢迎来到 Tensa Studio 本地语音工作台。今天我们直接在本地 GPU 上运行 \
         VoxCPM2，实现 48 kHz 高清流式语音合成与零样本声音克隆。",
    ),
];

/// What the web Studio's clone wizard says to record, used when asked.
pub const CLONE_SAMPLE_PROMPT: &str =
    "Hello everyone, this is my natural voice recorded quietly for voice cloning. \
     大家好，这是我在安静环境下录制的一段自然人声，用于生成清晰稳定的克隆音色。";

/// Fills the text with one of [`SAMPLE_TEXTS`].
pub fn fill_text(sample: &'static str) {
    update(move |state| sample.clone_into(&mut state.text));
}

/// Fills the high-fidelity prompt with the web Studio's sample.
pub fn fill_sample_prompt() {
    update(move |state| CLONE_SAMPLE_PROMPT.clone_into(&mut state.prompt_text));
}

/// The tone presets the Studio offers, as `(id, label, instruction)`.
pub const TONE_PRESETS: [(&str, &str, &str); 11] = [
    ("", "Natural Default", ""),
    (
        "tech-pod",
        "Tech Podcast",
        "calm conversational tech podcast host, clear articulation",
    ),
    (
        "studio-host",
        "Studio Host",
        "warm confident studio host, natural pacing",
    ),
    (
        "news",
        "News Anchor",
        "crisp authoritative news anchor, steady rhythm",
    ),
    (
        "bedtime",
        "Gentle Story",
        "soft gentle bedtime storyteller, unhurried warm tone",
    ),
    (
        "energetic",
        "Energetic",
        "upbeat enthusiastic creator, expressive dynamic energy",
    ),
    (
        "whisper",
        "Soft Whisper",
        "close intimate soft whisper, calm and delicate",
    ),
    (
        "bilingual",
        "Bilingual Tech",
        "clear bilingual technical lecturer, crisp English and Chinese",
    ),
    (
        "assistant",
        "Polite Helper",
        "friendly helpful assistant, polite and concise",
    ),
    (
        "intimate",
        "Warm Friendly",
        "warm natural friend chatting over coffee",
    ),
    ("__custom__", "Custom…", ""),
];

/// The dialect and speaking-style presets `CosyVoice3` offers, as
/// `(id, label, instruction)`.
pub const COSYVOICE3_STYLE_PRESETS: [(&str, &str, &str); 7] = [
    ("", "Natural", ""),
    (
        "podcast",
        "Warm Podcast",
        "请用自然温暖的播客主持人语气播报。",
    ),
    ("sichuan", "四川话", "请用四川话说这句话。"),
    ("cantonese", "粤语", "请用广东话说这句话。"),
    ("cheerful", "Cheerful", "请用开心轻快、充满活力的语气说。"),
    ("whisper", "Whisper", "请用轻声细语、温柔舒缓的语气说。"),
    ("__custom__", "Custom…", ""),
];

/// A clip: what the server kept, or what this device wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clip {
    /// Its id (the artifact's, or the temporary file's).
    pub id: String,
    /// What it says, as a title.
    pub title: String,
    /// How long it is, when known.
    pub duration_ms: Option<u64>,
    /// When it was made, in Unix seconds.
    pub created_at: u64,
    /// How many bytes the file is, when the server kept it.
    pub size_bytes: u64,
    /// The engine that made it, as the server's history notes it
    /// (`indextts`, `voxcpm2`), when it notes one.
    pub engine: Option<String>,
    /// The model that made it, by id.
    pub model_id: String,
    /// Where it lives.
    pub source: ClipSource,
}

/// Where a clip lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClipSource {
    /// The server's artifact, by id.
    Artifact(String),
    /// A file this device wrote.
    File(std::path::PathBuf),
}

impl Clip {
    /// The URL the player takes.
    #[must_use]
    pub fn url(&self) -> String {
        match &self.source {
            ClipSource::Artifact(artifact_id) => artifact_url(artifact_id),
            ClipSource::File(path) => format!("file://{}", path.display()),
        }
    }

    /// The artifact's id, when the server kept the clip.
    #[must_use]
    pub fn artifact_id(&self) -> Option<&str> {
        match &self.source {
            ClipSource::Artifact(artifact_id) => Some(artifact_id),
            ClipSource::File(_) => None,
        }
    }

    /// A clip this device wrote, made by `model`.
    #[must_use]
    pub fn local(
        title: String,
        duration_ms: Option<u64>,
        model: &str,
        path: std::path::PathBuf,
    ) -> Self {
        Self {
            id: api::dto::make_id("clip"),
            title,
            duration_ms,
            created_at: api::dto::unix_millis() / 1000,
            size_bytes: 0,
            engine: Some(engine_of(model)),
            model_id: model.to_owned(),
            source: ClipSource::File(path),
        }
    }

    /// Whether the clip is the server's to delete.
    #[must_use]
    pub fn is_kept_by_server(&self) -> bool {
        matches!(self.source, ClipSource::Artifact(_))
    }
}

/// The engine a model id names, as the server's history notes it.
#[must_use]
pub fn engine_of(model_id: &str) -> String {
    let lc = model_id.to_ascii_lowercase();
    if lc.contains("indextts") {
        "indextts".to_owned()
    } else if lc.contains("cosyvoice") {
        "cosyvoice3".to_owned()
    } else {
        "voxcpm2".to_owned()
    }
}

impl From<HistoryEntry> for Clip {
    fn from(entry: HistoryEntry) -> Self {
        Self {
            id: entry.id.clone(),
            title: entry.title,
            duration_ms: None,
            created_at: entry.created_at_unix_s,
            size_bytes: entry.size_bytes,
            engine: entry
                .metadata
                .get("engine")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
            model_id: entry.model_id,
            source: ClipSource::Artifact(entry.id),
        }
    }
}

/// How many of the server's clips a page of history shows, as the web Studio
/// does: 12 for `IndexTTS`, 15 for `VoxCPM` and `CosyVoice3`.
#[must_use]
pub fn history_shown(engine: TtsEngine) -> usize {
    match engine {
        TtsEngine::IndexTts => 12,
        TtsEngine::VoxCpm | TtsEngine::CosyVoice3 => 15,
    }
}

/// Whether `clip` is listed under `engine`, as the web Studio filters the
/// history: `IndexTTS` and `CosyVoice3` list what their engine or model made;
/// `VoxCPM` lists what carries no engine note or its own.
#[must_use]
pub fn clip_belongs(clip: &Clip, engine: TtsEngine) -> bool {
    let model_lc = clip.model_id.to_ascii_lowercase();
    let by_index = clip.engine.as_deref() == Some("indextts") || model_lc.contains("indextts");
    let by_cv3 = clip.engine.as_deref() == Some("cosyvoice3") || model_lc.contains("cosyvoice");
    match engine {
        TtsEngine::IndexTts => by_index,
        TtsEngine::CosyVoice3 => by_cv3,
        TtsEngine::VoxCpm => {
            !by_index
                && !by_cv3
                && clip
                    .engine
                    .as_deref()
                    .is_none_or(|engine| engine == "voxcpm2")
        }
    }
}

/// The clips the history lists under `engine`, newest first, as many as the
/// web Studio shows.
#[must_use]
pub fn history_for(engine: TtsEngine) -> Vec<Clip> {
    speech().with(|state| {
        state
            .clips
            .iter()
            .filter(|clip| clip_belongs(clip, engine))
            .take(history_shown(engine))
            .cloned()
            .collect()
    })
}

/// A reference clip to clone a voice from.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceAudio {
    /// The file's name.
    pub name: String,
    /// Its bytes, as base64 for the request.
    pub base64: String,
    /// How long the decoded clip is.
    pub duration_secs: Option<f64>,
}

impl ReferenceAudio {
    /// How the web Studio names a picked clip: `name (X.Xs)` when its length
    /// is known, else the name.
    #[must_use]
    pub fn label(&self) -> String {
        self.duration_secs.map_or_else(
            || self.name.clone(),
            |secs| format!("{} ({secs:.1}s)", self.name),
        )
    }
}

/// Which voice says it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum VoiceChoice {
    /// The engine's own voice, shaped by the instruction.
    #[default]
    Default,
    /// A built-in `VoxCPM` voice-design preset, by id.
    Preset(String),
    /// A cloned voice saved on the server, or an `IndexTTS` voice, by name.
    Saved(String),
}

impl VoiceChoice {
    /// The voice as a choice shows it.
    #[must_use]
    pub fn value(&self) -> String {
        match self {
            VoiceChoice::Default => "default".to_owned(),
            VoiceChoice::Preset(id) => format!("preset:{id}"),
            VoiceChoice::Saved(name) => format!("voice:{name}"),
        }
    }

    /// Reads back what [`VoiceChoice::value`] wrote.
    #[must_use]
    pub fn of(value: &str) -> Self {
        if let Some(id) = value.strip_prefix("preset:") {
            VoiceChoice::Preset(id.to_owned())
        } else if let Some(name) = value.strip_prefix("voice:") {
            VoiceChoice::Saved(name.to_owned())
        } else {
            VoiceChoice::Default
        }
    }
}

/// The instruction a request sends, as the web Studio's `effectiveInstruct`:
/// under a preset voice, the preset's own instruction merged with the tone's
/// (`base, tone`) when they differ; else the tone's, or the preset's when the
/// tone is silent.
#[must_use]
pub fn merged_instruct(preset: Option<&str>, tone: &str) -> String {
    let base = preset.map_or("", str::trim);
    if base.is_empty() || base == tone {
        tone.to_owned()
    } else if tone.is_empty() {
        base.to_owned()
    } else {
        format!("{base}, {tone}")
    }
}

/// The Speech page.
#[allow(clippy::struct_excessive_bools)] // a form of switches: the switches themselves
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechState {
    /// The engine.
    pub engine: TtsEngine,
    /// Which voice says it.
    pub voice: VoiceChoice,
    /// The tone chip chosen (an id of [`TONE_PRESETS`]).
    pub tone: String,
    /// The custom instruction, when the `Custom…` chip is chosen.
    pub custom_instruct: String,
    /// The speaking rate.
    pub speed: f32,
    /// The pitch shift, in semitones.
    pub pitch: f32,
    /// Whether the pitch is kept when the rate is not 1.
    pub preserve_pitch: bool,
    /// The language (`en`, `zh`), for `IndexTTS`.
    pub language: String,
    /// The `DeepSeek` API key for annotating a script, when the server has none.
    pub deepseek_key: String,
    /// Whether the script is being annotated.
    pub annotating: bool,
    /// The script as it was before the last annotation, to put back.
    pub text_before_annotate: Option<String>,
    /// Whether the `IndexTTS` inline control cheatsheet is open.
    pub cheatsheet_open: bool,
    /// What to say.
    pub text: String,
    /// A clip to clone the voice from.
    pub ref_audio: Option<ReferenceAudio>,
    /// A clip whose emotion the voice copies (`IndexTTS`).
    pub emo_audio: Option<ReferenceAudio>,
    /// The CFM guidance scale, as typed.
    pub cfg: String,
    /// The CFM ODE steps, as typed.
    pub steps: String,
    /// The sampling temperature, as typed.
    pub temperature: String,
    /// A seed for a reproducible clip, as typed.
    pub seed: String,
    /// The most audio patches per chunk, as typed.
    pub max_tokens: String,
    /// The weighted length of a chunk, as typed.
    pub chunk_units: String,
    /// The streaming chunk patches, as typed.
    pub stream_patches: String,
    /// Whether punctuation splits the text into chunks.
    pub auto_chunk: bool,
    /// Whether silence is trimmed from a reference clip.
    pub trim_vad: bool,
    /// Whether CFG-Zero* projection scaling is on.
    pub cfg_zero_star: bool,
    /// The emotion vector, for `IndexTTS` (`happy:0.6,calm:0.2`).
    pub emo: String,
    /// The 8-class emotion sliders, for `IndexTTS`: happy, angry, sad,
    /// afraid, disgusted, melancholic, surprised, calm.
    pub emo_vector: [f32; 8],
    /// How strongly the emotion vector applies.
    pub emo_alpha: String,
    /// The language model's top-k, for `IndexTTS`.
    pub top_k: String,
    /// Expressiveness (`top_k`) for `CosyVoice3` (official default `25`).
    pub cv3_top_k: String,
    /// The pause between paragraphs, in milliseconds, for `IndexTTS`.
    pub paragraph_pause_ms: String,
    /// Whether the voice carries over between sentences, for `IndexTTS`.
    pub continuity: bool,
    /// Whether the language model samples greedily, for `IndexTTS`.
    pub greedy: bool,
    /// Whether `IndexTTS` renders at 48 kHz instead of 22.05 kHz.
    pub hifi: bool,
    /// Whether the advanced fields show.
    pub advanced: bool,
    /// Whether a synthesis streams its audio while it is made.
    pub stream: bool,
    /// Whether a stream is being read right now.
    pub streaming: bool,
    /// Whether the live audition sounds right now (the web's `auditionActive`):
    /// from the first piece of audio until muted, stopped or ended.
    pub auditioning: bool,
    /// How far a synthesis is, in the web Studio's words (`Connecting to
    /// IndexTTS stream…`, `Completed`, `Failed`, `Cancelled`).
    pub status: Option<String>,
    /// The summary line of the clip made last: voice, language, speed, rate,
    /// audio and total time, first segment.
    pub summary: Option<String>,
    /// The sentence a streaming `IndexTTS` synthesis is on, while one runs.
    pub sentence: Option<String>,
    /// The name a cloned voice is saved under, as typed.
    pub save_name: String,
    /// What the reference clip says, for a high-fidelity voice (the clip is
    /// then also its prompt).
    pub prompt_text: String,
    /// Whether the chunks of the text were previewed, and how they split.
    pub chunks: Vec<String>,
    /// Whether a synthesis runs.
    pub busy: bool,
    /// Why the last one failed.
    pub error: Option<String>,
    /// The clips the server kept, newest first, every engine's.
    pub clips: Vec<Clip>,
    /// The one made last.
    pub latest: Option<Clip>,
    /// The latest clip's waveform bars, once its WAV is read.
    pub peaks: Vec<f32>,
    /// Whether the equivalent command was just copied.
    pub copied_cli: bool,
}

impl SpeechState {
    /// The instruction the tone chip stands for: the custom one when
    /// `Custom…` is chosen, else the preset's own.
    #[must_use]
    pub fn active_tone_instruct(&self) -> String {
        if self.tone == "__custom__" {
            return self.custom_instruct.trim().to_owned();
        }
        if self.engine == TtsEngine::CosyVoice3 {
            return COSYVOICE3_STYLE_PRESETS
                .iter()
                .find(|(id, _, _)| *id == self.tone)
                .map_or_else(String::new, |(_, _, text)| (*text).to_owned());
        }
        TONE_PRESETS
            .iter()
            .find(|(id, _, _)| *id == self.tone)
            .map_or_else(String::new, |(_, _, text)| (*text).to_owned())
    }

    /// Whether the script can be annotated: it says something, holds no inline
    /// control, and no annotation runs.
    #[must_use]
    pub fn can_annotate(&self) -> bool {
        !self.annotating && !self.text.trim().is_empty() && !self.text.contains("[[")
    }

    /// Whether the script is verse (it has a blank line), as the web tells
    /// the annotator with `poetry`.
    #[must_use]
    pub fn is_poetry(&self) -> bool {
        self.text.contains("\n\n")
    }

    /// Whether a voice can be saved: a reference clip and a name.
    #[must_use]
    pub fn can_save_voice(&self) -> bool {
        self.ref_audio.is_some() && !self.save_name.trim().is_empty()
    }
}

impl Default for SpeechState {
    fn default() -> Self {
        Self {
            engine: TtsEngine::default(),
            voice: VoiceChoice::Default,
            tone: String::new(),
            custom_instruct: String::new(),
            speed: 1.0,
            pitch: 0.0,
            preserve_pitch: true,
            // The web Studio's IndexTTS workbench opens on Mandarin.
            language: "zh".to_owned(),
            deepseek_key: String::new(),
            annotating: false,
            text_before_annotate: None,
            cheatsheet_open: false,
            // The web Studio starts with its second sample in the box.
            text: SAMPLE_TEXTS[1].1.to_owned(),
            ref_audio: None,
            emo_audio: None,
            cfg: "2.0".to_owned(),
            steps: "15".to_owned(),
            temperature: "1.0".to_owned(),
            seed: String::new(),
            // The web Studio's defaults, always sent.
            max_tokens: "2000".to_owned(),
            chunk_units: "180".to_owned(),
            stream_patches: "2".to_owned(),
            auto_chunk: true,
            trim_vad: true,
            cfg_zero_star: true,
            emo: String::new(),
            emo_vector: [0.0; 8],
            emo_alpha: "1.0".to_owned(),
            top_k: "3".to_owned(),
            cv3_top_k: "25".to_owned(),
            paragraph_pause_ms: "600".to_owned(),
            continuity: false,
            greedy: false,
            hifi: false,
            advanced: false,
            stream: true,
            streaming: false,
            auditioning: false,
            status: None,
            summary: None,
            sentence: None,
            save_name: String::new(),
            prompt_text: String::new(),
            chunks: Vec::new(),
            busy: false,
            error: None,
            clips: Vec::new(),
            latest: None,
            peaks: Vec::new(),
            copied_cli: false,
        }
    }
}

/// The Speech page's state.
#[must_use]
pub fn speech() -> Signal<SpeechState> {
    global()
}

/// Changes the state with `change`.
pub fn update(change: impl FnOnce(&mut SpeechState) + 'static) {
    speech().update(|state| change(state));
}

/// The voices the server has.
#[must_use]
pub fn voices() -> Signal<Voices> {
    global()
}

/// Opens on the page: reads the voices and the clips.
pub fn load() {
    runner::root_spawn(async move {
        load_voices().await;
        load_clips().await;
    });
}

/// Plays or stops a saved voice's reference clip.
pub fn preview_voice(name: &str) {
    api::speech::preview_voice(name);
}

/// Reads the voices again (the Refresh button).
pub fn reload_voices() {
    runner::root_spawn(async move { load_voices().await });
}

/// Reads the voices the server has.
pub async fn load_voices() {
    match api::speech::voices().await {
        Ok(list) => voices().set(list),
        Err(error) => log::debug!("speech voices: {error}"),
    }
}

/// A tone preset's label.
#[must_use]
pub fn tone_label(tone: &str) -> &'static str {
    TONE_PRESETS
        .iter()
        .find(|(id, _, _)| *id == tone)
        .map_or("Custom…", |(_, label, _)| *label)
}

/// Picks a tone preset chip.
pub fn pick_tone(id: &str) {
    let id = id.to_owned();
    update(move |state| state.tone = id);
}

/// The instruction a request sends: the tone's, merged with the preset
/// voice's own when one is chosen (the web Studio's `effectiveInstruct`).
#[must_use]
pub fn effective_instruct() -> String {
    speech().with(|state| {
        let preset = match &state.voice {
            VoiceChoice::Preset(id) => voices().with(|voices| {
                voices
                    .presets
                    .iter()
                    .find(|preset| preset.id == *id)
                    .map(|preset| preset.instruct.clone())
            }),
            VoiceChoice::Default | VoiceChoice::Saved(_) => None,
        };
        let tone = state.active_tone_instruct();
        merged_instruct(preset.as_deref(), &tone)
    })
}

/// Chooses the first registered `IndexTTS` voice when the engine is
/// `IndexTTS` and no voice is chosen, as the web's list does.
pub fn set_default_index_voice() {
    let first =
        voices().with(|voices| voices.indextts_voices.first().map(|voice| voice.id.clone()));
    let Some(first) = first else {
        return;
    };
    let chosen = speech().with(|state| {
        state.engine == TtsEngine::IndexTts && !matches!(state.voice, VoiceChoice::Saved(_))
    });
    if chosen {
        update(move |state| state.voice = VoiceChoice::Saved(first));
    }
}

/// Chooses the first saved voice when the engine is `CosyVoice3` and the
/// current selection is a `VoxCPM2` default or design preset.
pub fn set_default_cosyvoice_voice() {
    let first = voices().with(|voices| voices.voices.first().map(|voice| voice.name.clone()));
    let Some(first) = first else {
        return;
    };
    let needs_default = speech().with(|state| {
        state.engine == TtsEngine::CosyVoice3
            && state.ref_audio.is_none()
            && !matches!(state.voice, VoiceChoice::Saved(_))
    });
    if needs_default {
        update(move |state| state.voice = VoiceChoice::Saved(first));
    }
}

/// Picks a voice: a preset's id, a cloned voice's name, or the default.
pub fn pick_voice(value: &str) {
    let voice = VoiceChoice::of(value);
    update(move |state| state.voice = voice);
}

/// Reads a clip's waveform from its WAV: an artifact from the server, a file
/// from this device.
pub async fn load_peaks(clip: &Clip) {
    let bytes = match &clip.source {
        ClipSource::Artifact(id) => api::speech::artifact(id).await.ok(),
        ClipSource::File(path) => tokio::fs::read(path).await.ok(),
    };
    let Some(peaks) = bytes
        .as_deref()
        .and_then(|bytes| crate::audio::wav::read_wav(bytes).ok())
        .map(|wav| crate::audio::wav::peaks(&wav.samples, 180))
    else {
        return;
    };
    let id = clip.id.clone();
    speech().update(move |state| {
        if state.latest.as_ref().is_some_and(|latest| latest.id == id) {
            state.peaks = peaks;
        }
    });
}

/// The `voxcpm speak` command that says the same thing as the form, as the
/// web Studio mirrors it.
#[must_use]
pub fn cli_command() -> String {
    use std::fmt::Write as _;
    speech().with(|state| {
        let text: String = state.text.trim().chars().take(80).collect();
        let mut command = if state.engine == TtsEngine::CosyVoice3 {
            let payload = serde_json::json!({
                "model": state.engine.id(),
                "input": if text.is_empty() { "Hello" } else { text.as_str() },
                "stream": state.stream,
                "response_format": if state.stream { "pcm" } else { "wav" },
            });
            return format!(
                "curl -X POST http://127.0.0.1:8080/v1/audio/speech -H \"Content-Type: \
                 application/json\" -d '{payload}' -o out.{}",
                if state.stream { "pcm" } else { "wav" }
            );
        } else {
            format!(
                "voxcpm speak {}",
                serde_json::to_string(&if text.is_empty() {
                    "Hello".to_owned()
                } else {
                    text
                })
                .unwrap_or_else(|_| "\"Hello\"".to_owned())
            )
        };
        match &state.voice {
            VoiceChoice::Saved(name) => {
                let _ = write!(command, " --voice {name}");
            }
            VoiceChoice::Preset(id) => {
                let _ = write!(command, " --preset {id}");
            }
            VoiceChoice::Default => {}
        }
        let instruct = effective_instruct();
        if !instruct.is_empty() {
            let _ = write!(
                command,
                " --instruct {}",
                serde_json::to_string(&instruct).unwrap_or_default()
            );
        }
        if (state.speed - 1.0).abs() > 0.001 {
            let _ = write!(command, " --speed {}", state.speed);
        }
        if !state.preserve_pitch {
            command.push_str(" --no-preserve-pitch");
        }
        if state.pitch.abs() > 0.001 {
            let _ = write!(command, " --pitch {}", state.pitch);
        }
        if let Ok(steps) = state.steps.trim().parse::<u32>()
            && steps != 10
        {
            let _ = write!(command, " --steps {steps}");
        }
        if let Ok(cfg) = state.cfg.trim().parse::<f64>()
            && (cfg - 2.0).abs() > f64::EPSILON
        {
            let _ = write!(
                command,
                " --cfg {}",
                if cfg.fract().abs() < f64::EPSILON {
                    format!("{cfg:.0}")
                } else {
                    format!("{cfg:.1}")
                }
            );
        }
        if !state.seed.trim().is_empty() {
            let _ = write!(command, " --seed {}", state.seed.trim());
        }
        command
    })
}

/// Copies the equivalent command, and says so for a moment.
pub fn copy_cli() {
    let command = cli_command();
    speech().update(|state| state.copied_cli = true);
    crate::store::media::root_spawn(async move {
        set_clipboard_text(command).await;
    });
    drop(set_timeout(std::time::Duration::from_millis(1600), || {
        speech().update(|state| state.copied_cli = false);
    }));
}

/// How many of the server's clips are read, as the web Studio reads.
const HISTORY_FETCHED: usize = 30;

/// Reads the clips the server kept.
pub async fn load_clips() {
    match api::speech::history("tts", HISTORY_FETCHED).await {
        Ok(entries) => {
            speech().update(|state| state.clips = entries.into_iter().map(Clip::from).collect());
        }
        Err(error) => log::debug!("speech history: {error}"),
    }
}

/// Deletes a clip of the history (the web Studio's trash): the server's
/// artifact goes, and the list is read again; a file this device wrote is
/// only forgotten.
pub fn delete_clip(clip: &Clip) {
    match &clip.source {
        ClipSource::Artifact(id) => {
            let id = id.to_owned();
            runner::root_spawn(async move {
                match api::speech::delete_artifact(&id).await {
                    Ok(()) => load_clips().await,
                    Err(error) => {
                        speech().update(move |state| state.error = Some(error.to_string()));
                    }
                }
            });
        }
        ClipSource::File(_) => {
            let id = clip.id.clone();
            update(move |state| state.clips.retain(|clip| clip.id != id));
        }
    }
}

/// Asks the model to annotate the text as a director's script for `IndexTTS`
/// (emotions, pacing), and puts what it wrote in place of the text. Refused
/// while the script is empty, holds an inline control, or an annotation runs.
pub fn annotate() {
    let prepared = speech().with(|state| {
        if !state.can_annotate() {
            return None;
        }
        Some((
            state.text.trim().to_owned(),
            (!state.deepseek_key.trim().is_empty()).then(|| state.deepseek_key.trim().to_owned()),
            state.is_poetry(),
        ))
    });
    let Some((text, key, poetry)) = prepared else {
        return;
    };
    update(|state| {
        state.annotating = true;
        state.error = None;
    });
    runner::root_spawn(async move {
        let outcome = api::speech::annotate(&text, poetry, key.as_deref()).await;
        update(|state| state.annotating = false);
        match outcome {
            Ok(script) => update(move |state| {
                state.text_before_annotate = Some(state.text.clone());
                state.text = script;
            }),
            Err(error) => {
                let message = api::speech::annotate_error(&error);
                update(move |state| state.error = Some(message));
            }
        }
    });
}

/// Puts the script back as it was before the last annotation.
pub fn restore_before_annotate() {
    update(|state| {
        if let Some(text) = state.text_before_annotate.take() {
            state.text = text;
        }
    });
}

/// The web Studio's `IndexTTS` inline control snippets: the chip's label and
/// what it puts at the end of the script.
pub const DIRECTOR_SNIPPETS: [(&str, &str); 8] = [
    ("+ [[emo=平静:0.5]]", "[[emo=平静:0.5]]"),
    (
        "+ [[emo=低落:0.45,平静:0.25]]",
        "[[emo=低落:0.45,平静:0.25]]",
    ),
    ("+ [[emo=高兴:0.6]]", "[[emo=高兴:0.6]]"),
    ("+ [[temp=0.72]]", "[[temp=0.72]]"),
    ("+ [[speed=0.9]]", "[[speed=0.9]]"),
    ("+ [[pause=600]]", "[[pause=600]]"),
    ("+ [[reset]]", "[[reset]]"),
    ("+ <荇|xing4>", "<荇|xing4>"),
];

/// The `IndexTTS` languages, as the web Studio lists them: the code and its name.
pub const INDEX_LANGUAGES: [(&str, &str); 7] = [
    ("zh", "普通话 (zh)"),
    ("en", "English (en)"),
    ("zh/en", "中英混合 (zh/en)"),
    ("yue", "粤语 (yue)"),
    ("ja", "日本語 (ja)"),
    ("es", "Español (es)"),
    ("ar", "العربية (ar)"),
];

/// The inline control reference: the syntax and what it does.
pub const DIRECTOR_REFERENCE: [(&str, &str); 8] = [
    ("[[emo=低落:0.45,平静:0.25]]", "8-class emotion blend"),
    ("[[temp=0.72]]", "vocal inflection temperature"),
    ("[[speed=0.9]]", "speaking rate scale"),
    ("[[pause=600]]", "pause before utterance (ms)"),
    ("[[voice=tyr]]", "switch .itts_voice mid-script"),
    ("[[lang=zh]]", "switch language mid-script"),
    ("[[reset]]", "reset overrides to defaults"),
    ("<荇|xing4>", "explicit pinyin pronunciation"),
];

/// Appends an inline control to the script, as the web Studio's quick-insert
/// chips do.
pub fn insert_control(snippet: &'static str) {
    update(move |state| state.text.push_str(snippet));
}

/// Opens or shuts the inline control cheatsheet.
pub fn toggle_cheatsheet() {
    update(move |state| state.cheatsheet_open = !state.cheatsheet_open);
}

/// Which clip a pick fills.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipKind {
    /// The clip the voice is cloned from.
    Reference,
    /// The clip whose emotion the voice copies.
    Emotion,
}

/// Picks a reference clip for zero-shot cloning.
pub fn pick_reference_audio() {
    pick_audio(ClipKind::Reference);
}

/// Picks the clip whose emotion `IndexTTS` copies.
pub fn pick_emo_audio() {
    pick_audio(ClipKind::Emotion);
}

/// Picks an audio clip for `kind`.
pub fn pick_audio(kind: ClipKind) {
    runner::root_spawn(async move {
        let filter = FileFilter::new("Audio", ["wav", "mp3", "m4a", "flac", "ogg"]);
        let picked = pick_paths(nsh_core::file_dialog::OpenDialog::files().filter(filter)).await;
        let Some(path) = picked
            .unwrap_or_else(|error| {
                log::warn!("audio clip: {error}");
                None
            })
            .and_then(|paths| paths.into_iter().next())
        else {
            return;
        };
        take_audio(kind, path).await;
    });
}

/// Takes the file at `path` as `kind`'s clip: as the web Studio's browser
/// does, it is decoded to mono 16-bit WAV at its own rate, whatever its
/// format, and that WAV is what the request carries. A file that cannot be
/// read sets the page's error and leaves the clip as it was.
async fn take_audio(kind: ClipKind, path: std::path::PathBuf) {
    let name = path.file_name().map_or_else(
        || "clip".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let bytes = read_bytes(path.clone()).await;
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_owned);
    // Off the engine thread: a file decodes packet by packet.
    let decoded = super::off_thread(move || {
        to_wav(&bytes, extension.as_deref()).map_err(|error| error.to_string())
    })
    .await;
    let clip = match decoded {
        Ok(decoded) => ReferenceAudio {
            name: name.clone(),
            base64: base64(&decoded.wav),
            duration_secs: Some(decoded.duration.as_secs_f64()),
        },
        Err(error) => {
            log::warn!("audio clip {name}: {error}");
            let message = format!("{name} could not be used: {error}");
            update(move |state| state.error = Some(message));
            return;
        }
    };
    speech().update(move |state| match kind {
        ClipKind::Reference => state.ref_audio = Some(clip),
        ClipKind::Emotion => state.emo_audio = Some(clip),
    });
}

/// Drops the reference clip.
pub fn drop_reference_audio() {
    update(|state| state.ref_audio = None);
}

/// Drops the emotion clip.
pub fn drop_emo_audio() {
    update(|state| state.emo_audio = None);
}

fn number<T: std::str::FromStr>(value: &str) -> Option<T> {
    value.trim().parse::<T>().ok()
}

/// Whether the synthesis in flight was asked to stop.
static STOPPED: AtomicBool = AtomicBool::new(false);

/// Whether the live audition is silenced until the stream ends (the web
/// Studio's Mute Preview).
static MUTED: AtomicBool = AtomicBool::new(false);

/// The speaker playing the live audition, while one runs.
static LIVE_PLAYER: Mutex<Option<Arc<PcmPlayer>>> = Mutex::new(None);

/// The speaker playing the live audition, when one does.
fn live_player() -> Option<Arc<PcmPlayer>> {
    LIVE_PLAYER.lock().ok().and_then(|slot| slot.clone())
}

/// Puts `player` as the live audition's speaker (`None` clears it).
fn set_live_player(player: Option<Arc<PcmPlayer>>) {
    if let Ok(mut slot) = LIVE_PLAYER.lock() {
        *slot = player;
    }
}

/// Silences the live audition: what is queued is dropped and what follows
/// is not played, while the synthesis goes on and the clip is kept whole
/// (the web Studio's Mute Preview).
pub fn mute_preview() {
    MUTED.store(true, Ordering::Relaxed);
    if let Some(player) = live_player() {
        player.clear();
    }
    update(|state| state.auditioning = false);
}

/// Whether the live audition was muted.
#[must_use]
pub fn preview_muted() -> bool {
    MUTED.load(Ordering::Relaxed)
}

/// Stops the synthesis in flight: the stream ends at its next piece, the
/// speaker is emptied, and the page is free again (the web Studio's Stop).
pub fn stop() {
    STOPPED.store(true, Ordering::Relaxed);
    playback::stop();
    if let Some(player) = live_player() {
        player.clear();
    }
    speech().update(|state| {
        state.busy = false;
        state.streaming = false;
        state.auditioning = false;
        state.sentence = None;
        state.status = Some("Cancelled".to_owned());
    });
}

/// Whether the synthesis was stopped, and the flag is cleared for the next.
fn take_stopped() -> bool {
    STOPPED.swap(false, Ordering::Relaxed)
}

/// Whether the text is ready but `IndexTTS` has neither a registered voice
/// nor a reference clip to speak in: said before the server has to.
fn index_tts_without_a_voice() -> bool {
    let without = speech().with(|state| {
        state.engine == TtsEngine::IndexTts
            && !matches!(state.voice, VoiceChoice::Saved(_))
            && state.ref_audio.is_none()
            && !state.busy
            && !state.text.trim().is_empty()
    });
    if without {
        update(|state| {
            state.error = Some(
                "IndexTTS-2.5 needs a saved `.itts_voice` profile or a reference WAV: pick or \
                 record one under 01 · Speaker Voice."
                    .to_owned(),
            );
        });
    }
    without
}

/// What a synthesis says about itself while it runs: what its clip is
/// called, and what its summary line names.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamMeta {
    /// The clip's title (the text's start).
    pub title: String,
    /// The model id asked.
    pub model: String,
    /// The voice the summary names (`voiceId`, else `ref-wav`).
    pub voice: String,
    /// The language, for `IndexTTS`.
    pub language: Option<String>,
    /// The speaking rate.
    pub speed: f32,
}

/// The summary line under the web Studio's waveform: `voice · lang ·
/// speed× · Hz · audio Ns · total Ns · first segment Ns`, each time as the
/// web's `toFixed(2)` words it, and the first segment only when it is known.
#[must_use]
pub fn summary_line(
    voice: &str,
    language: Option<&str>,
    speed: f32,
    sample_rate: Option<u32>,
    duration_ms: Option<u64>,
    elapsed_ms: Option<u64>,
    first_segment_ms: Option<u64>,
) -> String {
    format!(
        "{voice} · {} · {speed:.1}× · {} Hz · audio {:.2}s · total {:.2}s{}",
        language.unwrap_or(""),
        sample_rate.unwrap_or(22_050),
        millis_as_secs(duration_ms.unwrap_or(0)),
        millis_as_secs(elapsed_ms.unwrap_or(0)),
        first_segment_ms.map_or_else(String::new, |ms| {
            format!(" · first segment {:.2}s", millis_as_secs(ms))
        }),
    )
}

/// A count of milliseconds as seconds.
#[allow(clippy::cast_precision_loss)] // a count of milliseconds fits a double exactly
fn millis_as_secs(ms: u64) -> f64 {
    (ms as f64) / 1000.0
}

/// The request the page's state makes, and what its stream says about
/// itself: `None` when a synthesis runs already or there is nothing to say.
/// With a reference clip, `IndexTTS` speaks in it, not in a profile: the web
/// Studio sends no voice then.
fn request_of(state: &SpeechState) -> Option<(SpeechRequest, StreamMeta)> {
    if state.busy || state.text.trim().is_empty() {
        return None;
    }
    let index_tts = state.engine == TtsEngine::IndexTts;
    let cosyvoice3 = state.engine == TtsEngine::CosyVoice3;
    // With a reference clip, `IndexTTS` and `CosyVoice3` speak in it rather
    // than a saved profile.
    let voice = match (
        &state.voice,
        (index_tts || cosyvoice3) && state.ref_audio.is_some(),
    ) {
        (VoiceChoice::Saved(name), false) => Some(name.clone()),
        _ => None,
    };
    let tone = state.active_tone_instruct();
    let request = SpeechRequest {
        model: state.engine.id(),
        input: state.text.trim().to_owned(),
        voice,
        preset: if cosyvoice3 {
            None
        } else {
            match &state.voice {
                VoiceChoice::Preset(id) => Some(id.clone()),
                VoiceChoice::Default | VoiceChoice::Saved(_) => None,
            }
        },
        instruct: (!tone.is_empty()).then_some(tone),
        speed: state.speed,
        pitch_semitones: (state.pitch.abs() > f32::EPSILON).then_some(state.pitch),
        preserve_pitch: Some(state.preserve_pitch),
        cfg_value: (!cosyvoice3).then(|| number::<f32>(&state.cfg)).flatten(),
        inference_timesteps: (!cosyvoice3)
            .then(|| number::<usize>(&state.steps))
            .flatten(),
        temperature: (!cosyvoice3)
            .then(|| number::<f32>(&state.temperature))
            .flatten(),
        stream_chunk_patches: (!cosyvoice3)
            .then(|| number::<usize>(&state.stream_patches))
            .flatten(),
        max_tokens: (!cosyvoice3)
            .then(|| number::<usize>(&state.max_tokens))
            .flatten(),
        chunk_max_units: (!cosyvoice3)
            .then(|| number::<usize>(&state.chunk_units))
            .flatten(),
        auto_chunk: (!cosyvoice3).then_some(state.auto_chunk),
        use_cfg_zero_star: (!cosyvoice3).then_some(state.cfg_zero_star),
        trim_silence_vad: (!cosyvoice3).then_some(state.trim_vad),
        ref_audio_base64: state.ref_audio.as_ref().map(|audio| audio.base64.clone()),
        emo_audio_base64: index_tts
            .then(|| state.emo_audio.as_ref().map(|audio| audio.base64.clone()))
            .flatten(),
        language: index_tts.then(|| state.language.clone()),
        emo: (index_tts && !state.emo.trim().is_empty()).then(|| state.emo.trim().to_owned()),
        emo_vector: (index_tts && state.emo_vector.iter().any(|value| *value > 0.001))
            .then_some(state.emo_vector),
        emo_alpha: index_tts.then(|| number::<f32>(&state.emo_alpha)).flatten(),
        top_k: if cosyvoice3 {
            number::<u32>(&state.cv3_top_k)
        } else {
            number::<u32>(&state.top_k)
        },
        paragraph_pause_ms: index_tts
            .then(|| number::<u32>(&state.paragraph_pause_ms))
            .flatten(),
        sample_rate: index_tts.then_some(if state.hifi { 48_000 } else { 22_050 }),
        continuity: index_tts.then_some(state.continuity),
        greedy: index_tts.then_some(state.greedy),
        seed: number::<u64>(&state.seed),
        stream: state.stream,
        response_format: if cosyvoice3 && state.stream {
            "pcm".to_owned()
        } else {
            "wav".to_owned()
        },
        save_artifact: true,
    };
    let meta = StreamMeta {
        // The summary names the voice, or the reference clip it speaks in.
        voice: match &state.voice {
            VoiceChoice::Saved(name) if !index_tts || state.ref_audio.is_none() => name.clone(),
            _ => "ref-wav".to_owned(),
        },
        title: request.input.chars().take(60).collect(),
        model: request.model.clone(),
        language: index_tts.then(|| state.language.clone()),
        speed: state.speed,
    };
    Some((request, meta))
}

/// Says the text with the engine and the voice chosen, plays the clip, and
/// adds it to the list. `false` when there is nothing to say, a synthesis
/// runs already, or `IndexTTS` has no voice to speak in.
#[must_use]
pub fn generate() -> bool {
    if index_tts_without_a_voice() {
        return false;
    }
    let prepared = speech().with(request_of);
    let Some((request, meta)) = prepared else {
        return false;
    };
    speech().update(|state| {
        state.busy = true;
        state.error = None;
        state.status = None;
        state.summary = None;
    });
    if speech().with(|state| state.stream) {
        stream_generate(&request, &meta);
        return true;
    }
    let index_tts = request.model.contains("indextts");
    STOPPED.store(false, Ordering::Relaxed);
    speech().update(move |state| {
        if index_tts {
            state.status = Some("Synthesizing WAV…".to_owned());
        }
    });
    let title = meta.title.clone();
    runner::root_spawn(async move {
        let outcome = api::speech::synthesize(&request).await;
        if take_stopped() {
            return;
        }
        speech().update(|state| state.busy = false);
        match outcome {
            Ok(synthesized) => {
                let clip = clip_of(&title, &synthesized, &request.model).await;
                playback::play(&clip.id, &clip.url(), None);
                let summary = index_tts.then(|| {
                    summary_line(
                        &meta.voice,
                        meta.language.as_deref(),
                        meta.speed,
                        synthesized.sample_rate,
                        synthesized.duration_ms,
                        synthesized.elapsed_ms,
                        None,
                    )
                });
                let listed = clip.clone();
                speech().update(move |state| {
                    state.clips.insert(0, listed.clone());
                    state.latest = Some(listed);
                    state.peaks.clear();
                    if index_tts {
                        state.status = Some("Completed".to_owned());
                        state.summary = summary;
                    }
                });
                load_peaks(&clip).await;
                load_clips().await;
            }
            Err(error) => speech().update(move |state| {
                state.error = Some(error.to_string());
                if index_tts {
                    state.status = Some("Failed".to_owned());
                }
            }),
        }
    });
    true
}

/// Says `request` with `stream: true`: the PCM plays on the speaker as it
/// arrives, and what arrived becomes the latest clip, a WAV this device keeps.
fn stream_generate(request: &SpeechRequest, meta: &StreamMeta) {
    let index_tts = request.model.contains("indextts");
    STOPPED.store(false, Ordering::Relaxed);
    MUTED.store(false, Ordering::Relaxed);
    speech().update(|state| {
        state.busy = true;
        state.streaming = true;
        state.auditioning = false;
        state.sentence = None;
        state.error = None;
        if index_tts {
            state.status = Some("Connecting to IndexTTS stream…".to_owned());
        }
    });
    // The stream is opened from a task, not from the press that asked for it:
    // the request goes out through `tokio::spawn`, which only a task (polled
    // in the runtime's context) may call — from a handler it panics with
    // "there is no reactor running".
    let request = request.clone();
    let meta = meta.clone();
    runner::root_spawn(async move {
        let (reader, items) = if index_tts {
            api::speech::stream_indextts(&request)
        } else {
            api::speech::stream_speech(&request)
        };
        // The reader runs as the audition's sibling: dropping the receiver
        // (on Stop) ends the request with it.
        runner::root_spawn(reader);
        audition(items, &meta);
    });
}

/// What an `IndexTTS` stream's `done` said, once it came.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Done {
    /// The rate the audio was made at.
    pub sample_rate: Option<u32>,
    /// How long the audio is.
    pub duration_ms: Option<u64>,
    /// How long the synthesis took, all told.
    pub elapsed_ms: Option<u64>,
    /// How long the first segment took to arrive.
    pub first_segment_ms: Option<u64>,
}

impl From<StreamItem> for Done {
    fn from(item: StreamItem) -> Self {
        let StreamItem::Done {
            sample_rate,
            duration_ms,
            elapsed_ms,
            first_segment_ms,
            ..
        } = item
        else {
            return Self::default();
        };
        Self {
            sample_rate,
            duration_ms,
            elapsed_ms,
            first_segment_ms,
        }
    }
}

fn default_stream_rate(model: &str) -> u32 {
    if model.to_ascii_lowercase().contains("cosyvoice") {
        24_000
    } else {
        48_000
    }
}

/// Plays a synthesis's stream as the live audition: each piece of PCM sounds
/// as it arrives (unless muted), the status follows it, and what arrived
/// becomes the latest clip, a WAV this device keeps. The `done` of an
/// `IndexTTS` stream writes the summary line.
#[allow(
    clippy::needless_pass_by_value,
    reason = "the receiver is owned by the task that reads it to its end"
)]
pub fn audition(mut items: tokio::sync::mpsc::Receiver<StreamItem>, meta: &StreamMeta) {
    let index_tts = meta.model.contains("indextts");
    let meta = meta.clone();
    runner::root_spawn(async move {
        let mut bytes: Vec<u8> = Vec::new();
        let mut sample_rate = default_stream_rate(&meta.model);
        let mut failure: Option<String> = None;
        let mut done: Option<Done> = None;
        while let Some(item) = items.recv().await {
            if STOPPED.load(Ordering::Relaxed) {
                // Stopped: drop what was queued and end the stream.
                drop(items);
                if let Some(player) = live_player() {
                    player.clear();
                }
                break;
            }
            match item {
                StreamItem::Started {
                    sample_rate: rate, ..
                } => {
                    sample_rate = rate;
                    let (player, failure) = match PcmPlayer::start(rate) {
                        Ok(player) => (Some(Arc::new(player)), None),
                        Err(error) => (None, Some(error)),
                    };
                    let sounding = player.is_some();
                    set_live_player(player);
                    speech().update(move |state| {
                        state.auditioning = sounding;
                        // A speaker that could not be opened is said, not
                        // suffered in silence under "auditioning live…".
                        if let Some(error) = failure {
                            state.error =
                                Some(format!("The clip could not be played live: {error}"));
                        }
                    });
                }
                StreamItem::Chunk(chunk) => {
                    bytes.extend_from_slice(&chunk);
                    if !MUTED.load(Ordering::Relaxed)
                        && let Some(player) = live_player()
                    {
                        player.push(&chunk);
                    }
                }
                StreamItem::Utterance { index, total, .. } => {
                    speech().update(move |state| {
                        state.status = Some(format!(
                            "Synthesizing segment {index} / {total} · auditioning live…"
                        ));
                    });
                }
                item @ StreamItem::Done { .. } => done = Some(Done::from(item)),
                StreamItem::Failed(message) => failure = Some(message),
            }
        }
        // Letting go of the speaker ends the stream once what was queued
        // played out.
        set_live_player(None);
        let stopped = take_stopped();
        speech().update(|state| {
            state.busy = false;
            state.streaming = false;
            state.auditioning = false;
            state.sentence = None;
        });
        if stopped {
            return;
        }
        if let Some(message) = failure {
            speech().update(move |state| {
                state.error = Some(message);
                if index_tts {
                    state.status = Some("Failed".to_owned());
                }
            });
            return;
        }
        let clip = keep_streamed_clip(&bytes, sample_rate, &meta).await;
        if let Some(clip) = clip.as_ref() {
            load_peaks(clip).await;
        }
        if index_tts {
            // The summary is the `done`'s to write, as the web Studio's is.
            let summary = done.map(|done| {
                summary_line(
                    &meta.voice,
                    meta.language.as_deref(),
                    meta.speed,
                    done.sample_rate,
                    done.duration_ms
                        .or_else(|| clip.as_ref().and_then(|clip| clip.duration_ms)),
                    done.elapsed_ms,
                    done.first_segment_ms,
                )
            });
            speech().update(move |state| {
                state.status = Some("Completed".to_owned());
                state.summary = summary;
            });
        }
        load_clips().await;
    });
}

/// Keeps what a stream played as a WAV this device holds, and makes it the
/// latest clip; `None` when nothing arrived.
async fn keep_streamed_clip(bytes: &[u8], sample_rate: u32, meta: &StreamMeta) -> Option<Clip> {
    if bytes.is_empty() {
        return None;
    }
    let samples: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32_768.0)
        .collect();
    let recording = crate::audio::recorder::Recording {
        samples,
        sample_rate,
        channels: 1,
    };
    let duration_ms = recording.duration().as_millis().try_into().ok();
    let path = std::env::temp_dir().join(format!("tensa-studio-{}.wav", api::dto::make_id("clip")));
    if let Err(error) = write_bytes(path.clone(), recording.wav()).await {
        // Not listed: a clip whose file is missing would fail when pressed.
        speech().update(move |state| state.error = Some(error));
        return None;
    }
    let clip = Clip::local(meta.title.clone(), duration_ms, &meta.model, path);
    let listed = clip.clone();
    speech().update(move |state| {
        state.clips.insert(0, listed.clone());
        state.latest = Some(listed);
        state.peaks.clear();
    });
    Some(clip)
}

/// Saves the reference clip as a voice under the name typed, slugified as the
/// web Studio does, with the name as its description; `false` when there is
/// no clip or no name. Once saved, the voice is chosen and the page returns
/// to Text to Speech.
#[must_use]
pub fn save_voice() -> bool {
    let prepared = speech().with(|state| {
        let display = state.save_name.trim();
        if display.is_empty() {
            return None;
        }
        let audio = state.ref_audio.as_ref()?;
        Some((
            display.to_owned(),
            audio.base64.clone(),
            (!state.prompt_text.trim().is_empty()).then(|| state.prompt_text.trim().to_owned()),
        ))
    });
    let Some((display, base64, prompt_text)) = prepared else {
        speech().update(|state| {
            state.error =
                Some("Pick a reference clip and type a name to save the voice.".to_owned());
        });
        return false;
    };
    let slug = slugify_voice_name(&display);
    runner::root_spawn(async move {
        match api::speech::save_voice(&slug, Some(&display), None, &base64, prompt_text.as_deref())
            .await
        {
            Ok(()) => {
                speech().update(move |state| {
                    state.save_name.clear();
                    state.prompt_text.clear();
                    state.voice = VoiceChoice::Saved(slug.clone());
                });
                stage().set(Stage::Speak);
                load_voices().await;
            }
            Err(error) => speech().update(move |state| state.error = Some(error.to_string())),
        }
    });
    true
}

/// `display` as a voice's slug name, as the web Studio makes it: lower-case,
/// runs of other characters as `-`, trimmed and cut to 32; a name too short
/// to say anything (`voice-xxxxx` of the clock) when nothing is left.
#[must_use]
pub fn slugify_voice_name(display: &str) -> String {
    let mut slug = String::with_capacity(32);
    let mut dash = false;
    for character in display.to_lowercase().chars() {
        if character.is_ascii_lowercase() || character.is_ascii_digit() {
            if dash {
                if !slug.is_empty() {
                    slug.push('-');
                }
                dash = false;
            }
            if slug.chars().count() < 32 {
                slug.push(character);
            }
        } else {
            dash = true;
        }
    }
    if slug.chars().count() >= 2 {
        return slug;
    }
    format!("voice-{}", base36(api::dto::unix_millis()))
}

/// `n` in base 36, its last five digits.
fn base36(mut n: u64) -> String {
    const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut out = [b'0'; 5];
    for slot in out.iter_mut().rev() {
        *slot = DIGITS[usize::try_from(n % 36).unwrap_or(0)];
        n /= 36;
    }
    String::from_utf8(out.to_vec()).unwrap_or_default()
}

/// A seed for the dice: a number under a million, from the clock and a
/// counter (nothing security-sensitive rides on it).
#[must_use]
pub fn roll_seed() -> String {
    static ROLLS: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    let mixed = u64::try_from(nanos).unwrap_or(0)
        ^ ROLLS.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    (mixed % 1_000_000).to_string()
}

/// Deletes a saved cloned voice; the default voice is chosen again if it was
/// the one chosen.
pub fn delete_voice(name: &str) {
    let name = name.to_owned();
    runner::root_spawn(async move {
        match api::speech::delete_voice(&name).await {
            Ok(()) => {
                speech().update(move |state| {
                    if state.voice == VoiceChoice::Saved(name.clone()) {
                        state.voice = VoiceChoice::Default;
                    }
                });
                load_voices().await;
            }
            Err(error) => speech().update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Previews how the text at hand splits into chunks.
pub fn preview_chunks() {
    let (text, units) = speech().with(|state| {
        (
            state.text.trim().to_owned(),
            state.chunk_units.trim().parse::<usize>().ok(),
        )
    });
    if text.is_empty() {
        return;
    }
    runner::root_spawn(async move {
        match api::speech::chunk_preview(&text, units).await {
            Ok(chunks) => speech().update(|state| state.chunks = chunks),
            Err(error) => speech().update(|state| state.error = Some(error.to_string())),
        }
    });
}

/// The clip a synthesis made: the server's artifact when it kept one, else a
/// file this device wrote.
async fn clip_of(title: &str, synthesized: &api::speech::Synthesized, model: &str) -> Clip {
    if let Some(artifact_id) = synthesized.artifact_id.as_deref() {
        return Clip {
            id: artifact_id.to_owned(),
            title: title.to_owned(),
            duration_ms: synthesized.duration_ms,
            created_at: api::dto::unix_millis() / 1000,
            size_bytes: u64::try_from(synthesized.bytes.len()).unwrap_or(0),
            engine: Some(engine_of(model)),
            model_id: model.to_owned(),
            source: ClipSource::Artifact(artifact_id.to_owned()),
        };
    }
    let name = format!("tensa-studio-{}.wav", api::dto::make_id("clip"));
    let path = std::env::temp_dir().join(&name);
    let written = write_bytes(path.clone(), synthesized.bytes.clone()).await;
    if let Err(error) = written {
        log::warn!("could not keep the clip: {error}");
    }
    Clip::local(title.to_owned(), synthesized.duration_ms, model, path)
}

/// Plays or stops a clip.
pub fn toggle(clip: &Clip) {
    playback::toggle(&clip.id, &clip.url());
}

/// Saves the latest clip where the user chooses.
pub fn save_latest() {
    let Some(clip) = speech().with(|state| state.latest.clone()) else {
        return;
    };
    save_clip(&clip);
}

/// Saves a clip where the user chooses.
pub fn save_clip(clip: &Clip) {
    let clip = clip.clone();
    let file_name = format!("{}.wav", runner::sanitize(&clip.title));
    runner::root_spawn(async move {
        let dialog = SaveDialog::new()
            .file_name(file_name)
            .filter(FileFilter::new("WAV", ["wav"]))
            .title("Save the clip");
        let Some(path) = pick_save_path(dialog).await.unwrap_or_else(|error| {
            log::warn!("save clip: {error}");
            None
        }) else {
            return;
        };
        let bytes = if let Some(artifact_id) = clip.artifact_id() {
            match api::speech::artifact(artifact_id).await {
                Ok(bytes) => bytes,
                Err(error) => {
                    speech().update(|state| state.error = Some(error.to_string()));
                    return;
                }
            }
        } else {
            let ClipSource::File(path) = &clip.source else {
                return;
            };
            read_bytes(path.clone()).await
        };
        if let Err(error) = write_bytes(path, bytes).await {
            speech().update(|state| state.error = Some(error));
        }
    });
}

async fn read_bytes(path: std::path::PathBuf) -> Vec<u8> {
    tokio::fs::read(path).await.unwrap_or_default()
}

async fn write_bytes(path: std::path::PathBuf, bytes: Vec<u8>) -> Result<(), String> {
    tokio::fs::write(path, bytes)
        .await
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn entry(id: &str, model: &str, engine: Option<&str>, size: u64) -> HistoryEntry {
        HistoryEntry {
            id: id.to_owned(),
            capability: "tts".to_owned(),
            model_id: model.to_owned(),
            mime_type: "audio/wav".to_owned(),
            extension: "wav".to_owned(),
            size_bytes: size,
            title: "Hello".to_owned(),
            created_at_unix_s: 5,
            metadata: serde_json::json!({ "engine": engine }),
        }
    }

    #[test]
    fn test_should_take_the_stop_once_and_then_let_the_next_run() {
        assert!(!take_stopped());
        STOPPED.store(true, Ordering::Relaxed);
        // The run in flight takes the flag; the next one starts clean.
        assert!(take_stopped());
        assert!(!take_stopped());
    }

    #[test]
    fn test_should_make_a_clip_of_a_history_entry() {
        let clip: Clip = entry("art-1", "voxcpm2-8bit", Some("voxcpm2"), 10).into();
        assert_eq!(clip.artifact_id(), Some("art-1"));
        assert_eq!(clip.source, ClipSource::Artifact("art-1".to_owned()));
        assert_eq!(clip.size_bytes, 10);
        assert_eq!(clip.engine.as_deref(), Some("voxcpm2"));
    }

    #[test]
    fn test_should_list_each_engines_clips_as_the_web_studio_filters_them() {
        let index = Clip::from(entry("a", "indextts-2.5", Some("indextts"), 1));
        let index_untagged = Clip::from(entry("b", "IndexTTS-2.5", None, 1));
        let vox = Clip::from(entry("c", "voxcpm2-8bit", Some("voxcpm2"), 1));
        let untagged = Clip::from(entry("d", "voxcpm2-8bit", None, 1));
        let cv3 = Clip::from(entry("e", "cosyvoice3-8bit", Some("cosyvoice3"), 1));
        assert!(clip_belongs(&index, TtsEngine::IndexTts));
        assert!(clip_belongs(&index_untagged, TtsEngine::IndexTts));
        assert!(!clip_belongs(&vox, TtsEngine::IndexTts));
        assert!(!clip_belongs(&cv3, TtsEngine::IndexTts));
        assert!(clip_belongs(&vox, TtsEngine::VoxCpm));
        assert!(clip_belongs(&untagged, TtsEngine::VoxCpm));
        assert!(!clip_belongs(&index, TtsEngine::VoxCpm));
        assert!(!clip_belongs(&cv3, TtsEngine::VoxCpm));
        assert!(clip_belongs(&cv3, TtsEngine::CosyVoice3));
        assert!(!clip_belongs(&vox, TtsEngine::CosyVoice3));
        assert_eq!(engine_of("cosyvoice3-8bit"), "cosyvoice3");
        assert_eq!(history_shown(TtsEngine::IndexTts), 12);
        assert_eq!(history_shown(TtsEngine::VoxCpm), 15);
        assert_eq!(history_shown(TtsEngine::CosyVoice3), 15);
    }

    #[test]
    fn test_should_write_and_read_a_voice_choice_back() {
        assert_eq!(VoiceChoice::Default.value(), "default");
        assert_eq!(VoiceChoice::Preset("p1".to_owned()).value(), "preset:p1");
        assert_eq!(VoiceChoice::Saved("mine".to_owned()).value(), "voice:mine");
        assert_eq!(
            VoiceChoice::of("preset:p1"),
            VoiceChoice::Preset("p1".to_owned())
        );
        assert_eq!(
            VoiceChoice::of("voice:mine"),
            VoiceChoice::Saved("mine".to_owned())
        );
        assert_eq!(VoiceChoice::of("default"), VoiceChoice::Default);
        assert_eq!(VoiceChoice::of("anything else"), VoiceChoice::Default);
    }

    #[test]
    fn test_should_name_the_tone_presets() {
        assert_eq!(tone_label(""), "Natural Default");
        assert_eq!(tone_label("news"), "News Anchor");
        assert_eq!(tone_label("missing"), "Custom…");
    }

    #[test]
    fn test_should_merge_the_tone_with_the_preset_voice_as_the_web_does() {
        assert_eq!(merged_instruct(None, "warm"), "warm");
        assert_eq!(merged_instruct(None, ""), "");
        assert_eq!(merged_instruct(Some("calm narrator"), ""), "calm narrator");
        assert_eq!(
            merged_instruct(Some("calm narrator"), "warm"),
            "calm narrator, warm"
        );
        assert_eq!(merged_instruct(Some(" warm "), "warm"), "warm");
    }

    #[test]
    fn test_should_open_as_the_web_studio_does() {
        let state = SpeechState::default();
        assert_eq!(state.language, "zh");
        assert!(state.stream, "Stream & Audition Live is on");
        assert_eq!(state.max_tokens, "2000");
        assert_eq!(state.chunk_units, "180");
        assert_eq!(state.stream_patches, "2");
        assert_eq!(state.active_tone_instruct(), "");
        let custom = SpeechState {
            tone: "__custom__".to_owned(),
            custom_instruct: "  warm radio host ".to_owned(),
            ..SpeechState::default()
        };
        assert_eq!(custom.active_tone_instruct(), "warm radio host");
    }

    #[test]
    fn test_should_guard_the_annotation_and_tell_verse() {
        let plain = SpeechState::default();
        assert!(plain.can_annotate());
        assert!(!plain.is_poetry());
        let empty = SpeechState {
            text: "  ".to_owned(),
            ..SpeechState::default()
        };
        assert!(!empty.can_annotate());
        let controlled = SpeechState {
            text: "Hi [[emo=高兴:0.6]]".to_owned(),
            ..SpeechState::default()
        };
        assert!(
            !controlled.can_annotate(),
            "a script with a control is not annotated again"
        );
        let poem = SpeechState {
            text: "a\n\nb".to_owned(),
            ..SpeechState::default()
        };
        assert!(poem.is_poetry());
    }

    #[test]
    fn test_should_slugify_a_voice_name_as_the_web_studio_does() {
        assert_eq!(slugify_voice_name("Tyr Podcast Voice"), "tyr-podcast-voice");
        assert_eq!(
            slugify_voice_name("  --My--Great__Voice!!  "),
            "my-great-voice"
        );
        assert_eq!(slugify_voice_name("a".repeat(40).as_str()), "a".repeat(32));
        let short = slugify_voice_name("中");
        assert!(short.starts_with("voice-") && short.len() == 11, "{short}");
    }

    #[test]
    fn test_should_word_the_summary_line_as_the_web_studio_does() {
        assert_eq!(
            summary_line(
                "warm",
                Some("zh"),
                1.0,
                Some(22_050),
                Some(1500),
                Some(2875),
                None
            ),
            "warm · zh · 1.0× · 22050 Hz · audio 1.50s · total 2.88s"
        );
        assert_eq!(
            summary_line(
                "ref-wav",
                Some("zh"),
                1.5,
                Some(48_000),
                Some(1234),
                Some(500),
                Some(457)
            ),
            "ref-wav · zh · 1.5× · 48000 Hz · audio 1.23s · total 0.50s · first segment 0.46s"
        );
        assert_eq!(
            summary_line("v", None, 1.0, None, None, None, None),
            "v ·  · 1.0× · 22050 Hz · audio 0.00s · total 0.00s"
        );
    }

    #[test]
    fn test_should_name_a_reference_clip_with_its_length() {
        let named = ReferenceAudio {
            name: "a.wav".to_owned(),
            base64: String::new(),
            duration_secs: Some(1.46),
        };
        assert_eq!(named.label(), "a.wav (1.5s)");
        let plain = ReferenceAudio {
            duration_secs: None,
            ..named
        };
        assert_eq!(plain.label(), "a.wav");
    }

    #[test]
    fn test_should_roll_a_seed_under_a_million() {
        let seed = roll_seed().parse::<u64>().unwrap();
        assert!(seed < 1_000_000);
    }
}
