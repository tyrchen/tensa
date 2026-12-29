//! On-demand IndexTTS-2.5 expressive TTS loader, director script execution (`[[emo=...]]`),
//! NDJSON per-utterance streaming, DeepSeek pacing annotation, and `.itts_voice` profile
//! management backed by [`tensa_runtime::ModelManager`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{any::Any, path::PathBuf, str::FromStr, sync::Arc, time::Instant};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use secrecy::SecretString;
use serde::Serialize;
use tensa_core::Backend;
use tensa_index_tts::{
    core::{
        CfmParams, DurationFactor, EmoAlpha, EngineConfig, IndexTtsEngine, Language, SampleRate,
        SamplingParams, SpeakerSource, SynthesisRequest, SynthesisText, Temperature, TopK, VoiceId,
        VoiceStore, config::EmotionVector, dsp::encode_wav_i16_bytes, models::CoreMetal,
        voice::default_voices_dir,
    },
    director::{Director, DirectorConfig, plan_utterances, prepend_silence},
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tokio::sync::mpsc;

/// Resident IndexTTS-2.5 synthesis engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle explicitly stops the dedicated `index-tts-metal-worker` OS thread and
/// reclaims all Metal weight buffers and KV-cache state inside an Objective-C autorelease pool.
#[derive(Debug)]
pub struct LoadedIndexTts {
    engine: IndexTtsEngine,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedIndexTts {
    /// Starts IndexTTS-2.5 bound to the shared daemon [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if Metal sharing or model initialization fails.
    pub fn spawn_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        voices_dir: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        CoreMetal::init_shared_context(Arc::clone(&backend)).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to bind shared MetalContext for IndexTTS: {err}"),
            }
        })?;
        let before = backend.current_allocated_bytes() as u64;
        let cfg = EngineConfig::builder()
            .model_dir(Some(model_dir))
            .voices_dir(voices_dir)
            .build();
        let engine = IndexTtsEngine::start(cfg).map_err(|err| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason: err.to_string(),
        })?;
        let after = backend.current_allocated_bytes() as u64;
        let delta = after.saturating_sub(before);
        let memory_bytes = delta.max(estimated_floor_bytes);
        Ok(Self {
            engine,
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Tts],
        })
    }

    /// Clones the thread-safe [`IndexTtsEngine`] handle.
    #[must_use]
    pub fn engine(&self) -> IndexTtsEngine {
        self.engine.clone()
    }
}

impl Drop for LoadedIndexTts {
    fn drop(&mut self) {
        let _ = self.engine.stop();
        tracing::info!(
            model_id = %self.model_id,
            "IndexTTS-2.5 worker stopped and reclaimed Metal GPU memory"
        );
    }
}

impl LoadedModel for LoadedIndexTts {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        std::collections::BTreeMap::from([("engine".to_owned(), "indextts-2.5".to_owned())])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for IndexTTS-2.5 sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct IndexTtsLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    voices_dir: Option<PathBuf>,
}

impl IndexTtsLoader {
    /// Creates a new on-demand IndexTTS-2.5 loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        voices_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            voices_dir,
        }
    }
}

impl ModelLoader for IndexTtsLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedIndexTts::spawn_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.voices_dir.clone(),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Normalized synthesis parameters forwarded from `/v1/audio/speech` and
/// `/v1/audio/indextts/stream` to IndexTTS-2.5.
#[derive(Debug)]
pub struct IndexTtsSynthParams<'a> {
    /// Text or `[[emo=...]]` director script to synthesize.
    pub text: &'a str,
    /// Optional `.itts_voice` profile identifier.
    pub voice: Option<&'a str>,
    /// Optional raw reference WAV bytes for zero-shot cloning.
    pub ref_wav: Option<&'a [u8]>,
    /// Optional raw emotion reference WAV bytes.
    pub emo_wav: Option<&'a [u8]>,
    /// Optional 8-class emotion vector `[happy, angry, sad, afraid, disgusted, melancholic,
    /// surprised, calm]`.
    pub emo_vector: Option<[f32; 8]>,
    /// Optional compact emotion spec string (e.g. `"melancholic:0.45,calm:0.25"`).
    pub emo_spec: Option<&'a str>,
    /// Optional emotion blending alpha (`0.0..=2.0`, default `1.0`).
    pub emo_alpha: Option<f32>,
    /// Speaking rate multiplier (`0.25..=4.0`, default `1.0`).
    pub speed: f32,
    /// Paragraph pause in milliseconds for blank-line / director scripts (`0..=5000`, default
    /// `600`).
    pub paragraph_pause_ms: Option<u32>,
    /// Output sample rate (`22050` native or `48000` bandwidth-extended).
    pub sample_rate: Option<u32>,
    /// Enable cross-segment GPT prefix prosody continuity.
    pub continuity: bool,
    /// Optional GPT sampling temperature (`0.05..=2.0`).
    pub temperature: Option<f32>,
    /// Optional GPT top-k (`0..=8194`, default `3`).
    pub top_k: Option<u32>,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Optional greedy decoding toggle.
    pub greedy: bool,
    /// Optional language tag (`zh`, `en`, `zh/en`, `yue`, `ja`, `es`, `ar`).
    pub language: Option<&'a str>,
    /// Output format (`"wav"` or `"pcm"`).
    pub format: &'a str,
}

/// Result of one IndexTTS-2.5 synthesis call ready for HTTP response emission.
#[derive(Debug)]
pub struct IndexTtsSynthOutcome {
    /// MIME content type (`"audio/wav"` or `"audio/pcm"`).
    pub content_type: &'static str,
    /// Encoded audio payload bytes.
    pub payload: Vec<u8>,
    /// File extension (`"wav"` or `"pcm"`).
    pub ext: &'static str,
    /// Output PCM sample rate in Hz.
    pub sample_rate: u32,
    /// Generated audio duration in milliseconds.
    pub duration_ms: u64,
    /// Synthesis wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
}

/// Serializable `.itts_voice` summary exposed by `GET /v1/audio/voices`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexTtsVoiceDto {
    /// Voice identifier (without `.itts_voice` suffix).
    pub id: String,
    /// Approximate duration of the reference prompt in seconds.
    pub duration_secs: f32,
    /// File size in bytes.
    pub size_bytes: u64,
}

/// Lists all saved `.itts_voice` profiles in the default IndexTTS voice directory.
pub async fn list_indextts_voices() -> Vec<IndexTtsVoiceDto> {
    let dir = default_voices_dir();
    let Ok(store) = VoiceStore::new(dir) else {
        return Vec::new();
    };
    let Ok(entries) = store.list() else {
        return Vec::new();
    };
    entries
        .into_iter()
        .map(|entry| IndexTtsVoiceDto {
            id: entry.voice_id,
            duration_secs: entry.duration_secs,
            size_bytes: entry.size_bytes,
        })
        .collect()
}

struct PreparedIndexTts {
    base_req: SynthesisRequest,
    paragraph_pause_ms: u32,
    _temp_ref_guard: Option<tempfile::NamedTempFile>,
    _temp_emo_guard: Option<tempfile::NamedTempFile>,
}

fn prepare_indextts_request(
    engine: &IndexTtsEngine,
    params: &IndexTtsSynthParams<'_>,
) -> Result<PreparedIndexTts, String> {
    let temp_ref_guard: Option<tempfile::NamedTempFile>;
    let temp_emo_guard: Option<tempfile::NamedTempFile>;

    let speaker = if let Some(wav_bytes) = params.ref_wav {
        let mut tmp = tempfile::Builder::new()
            .prefix("tensa-itts-ref-")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| format!("failed to create temp ref wav: {e}"))?;
        std::io::Write::write_all(&mut tmp, wav_bytes)
            .map_err(|e| format!("failed to write temp ref wav: {e}"))?;
        let path = tmp.path().to_path_buf();
        temp_ref_guard = Some(tmp);
        SpeakerSource::ReferenceAudio(path)
    } else if let Some(voice_name) = params.voice.map(str::trim).filter(|s| !s.is_empty()) {
        temp_ref_guard = None;
        let vid = VoiceId::new(voice_name).map_err(|e| format!("invalid IndexTTS voice: {e}"))?;
        SpeakerSource::VoiceId(vid)
    } else {
        temp_ref_guard = None;
        let voices = engine
            .voice_store()
            .list()
            .map_err(|e| format!("failed to list IndexTTS voices: {e}"))?;
        let first = voices.into_iter().next().ok_or_else(|| {
            "IndexTTS-2.5 requires a saved `.itts_voice` profile (`voice`) or `ref_audio_base64` \
             reference WAV"
                .to_owned()
        })?;
        let vid = VoiceId::new(first.voice_id)
            .map_err(|e| format!("invalid default IndexTTS voice: {e}"))?;
        SpeakerSource::VoiceId(vid)
    };

    let emo_audio_path = if let Some(wav_bytes) = params.emo_wav {
        let mut tmp = tempfile::Builder::new()
            .prefix("tensa-itts-emo-")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| format!("failed to create temp emo wav: {e}"))?;
        std::io::Write::write_all(&mut tmp, wav_bytes)
            .map_err(|e| format!("failed to write temp emo wav: {e}"))?;
        let path = tmp.path().to_path_buf();
        temp_emo_guard = Some(tmp);
        Some(path)
    } else {
        temp_emo_guard = None;
        None
    };

    let language = parse_indextts_language(params.language, params.text)?;

    let duration_factor = DurationFactor::new(params.speed.recip())
        .map_err(|e| format!("invalid speed for IndexTTS: {e}"))?;
    let cfm = CfmParams::builder()
        .duration_factor(duration_factor)
        .build();

    let mut sampling = SamplingParams::default();
    sampling.greedy = params.greedy;
    sampling.seed = params.seed;
    if let Some(t) = params.temperature {
        sampling.temperature = Temperature::new(t).map_err(|e| e.to_string())?;
    }
    if let Some(k) = params.top_k {
        sampling.top_k = TopK::new(k).map_err(|e| e.to_string())?;
    }

    let emo_vector = if let Some(arr) = params.emo_vector {
        Some(EmotionVector::new(arr).map_err(|e| e.to_string())?)
    } else if let Some(spec) = params.emo_spec.map(str::trim).filter(|s| !s.is_empty()) {
        EmotionVector::parse_spec(spec).map_err(|e| e.to_string())?
    } else {
        None
    };
    let emo_alpha = match params.emo_alpha {
        Some(a) => EmoAlpha::new(a).map_err(|e| e.to_string())?,
        None => EmoAlpha::default(),
    };

    let sample_rate = match params.sample_rate {
        Some(48_000) => SampleRate::Hifi,
        _ => SampleRate::Native,
    };

    let synth_text = SynthesisText::new(params.text).map_err(|e| e.to_string())?;
    let base_req = SynthesisRequest::builder()
        .text(synth_text)
        .speaker(speaker)
        .language(language)
        .sampling(sampling)
        .cfm(cfm)
        .emo_audio_path(emo_audio_path)
        .emo_alpha(emo_alpha)
        .emo_vector(emo_vector)
        .sample_rate(sample_rate)
        .continuity(params.continuity)
        .build();

    let paragraph_pause_ms = params.paragraph_pause_ms.unwrap_or(600).min(5_000);
    Ok(PreparedIndexTts {
        base_req,
        paragraph_pause_ms,
        _temp_ref_guard: temp_ref_guard,
        _temp_emo_guard: temp_emo_guard,
    })
}

/// Runs expressive synthesis on `engine`, supporting `.itts_voice` profiles, inline reference WAV
/// cloning, 8-class emotion vectors, and `[[emo=...]]`/`[[pause=...]]`/`[[speed=...]]` director
/// scripts.
///
/// # Errors
/// Returns a human-readable validation or synthesis error string.
pub async fn synthesize_indextts(
    engine: &IndexTtsEngine,
    params: IndexTtsSynthParams<'_>,
) -> Result<IndexTtsSynthOutcome, String> {
    let started = Instant::now();
    let prepared = prepare_indextts_request(engine, &params)?;
    let sample_rate = prepared.base_req.sample_rate.hz();
    let mut pcm_i16: Vec<i16> = Vec::new();

    if params.text.contains("[[") || params.text.contains("\n\n") {
        let plan = plan_utterances(&prepared.base_req, prepared.paragraph_pause_ms)
            .map_err(|e| format!("invalid director script: {e}"))?;
        for part in plan.utterances {
            let mut res = engine
                .synthesize(part.request)
                .await
                .map_err(|e| e.to_string())?;
            prepend_silence(&mut res.pcm_i16, sample_rate, part.pause_before_ms)
                .map_err(|e| format!("failed to insert director silence: {e}"))?;
            pcm_i16.extend_from_slice(&res.pcm_i16);
        }
    } else {
        let res = engine
            .synthesize(prepared.base_req)
            .await
            .map_err(|e| e.to_string())?;
        pcm_i16 = res.pcm_i16;
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let duration_ms = ((pcm_i16.len() as f64 / f64::from(sample_rate)) * 1000.0).round() as u64;
    let elapsed_ms = started.elapsed().as_millis() as u64;

    if params.format == "pcm" {
        let mut payload = Vec::with_capacity(pcm_i16.len().saturating_mul(2));
        for sample in pcm_i16 {
            payload.extend_from_slice(&sample.to_le_bytes());
        }
        Ok(IndexTtsSynthOutcome {
            content_type: "audio/pcm",
            payload,
            ext: "pcm",
            sample_rate,
            duration_ms,
            elapsed_ms,
        })
    } else {
        let payload = encode_wav_i16_bytes(&pcm_i16, sample_rate)
            .map_err(|e| format!("failed to encode IndexTTS WAV: {e}"))?;
        Ok(IndexTtsSynthOutcome {
            content_type: "audio/wav",
            payload,
            ext: "wav",
            sample_rate,
            duration_ms,
            elapsed_ms,
        })
    }
}

/// Streams IndexTTS-2.5 utterances incrementally as NDJSON events (`chunk` / `done` / `error`)
/// while accumulating the complete WAV bytes for optional artifact persistence.
pub async fn synthesize_indextts_stream(
    engine: IndexTtsEngine,
    params: IndexTtsSynthParams<'_>,
    tx: mpsc::Sender<serde_json::Value>,
) -> Result<(Vec<u8>, u32, u64, u64), String> {
    let started = Instant::now();
    let prepared = prepare_indextts_request(&engine, &params)?;
    let sample_rate = prepared.base_req.sample_rate.hz();

    let plan = plan_utterances(&prepared.base_req, prepared.paragraph_pause_ms)
        .map_err(|e| format!("invalid director script: {e}"))?;
    let total = plan.utterances.len().max(1);
    let mut full_pcm: Vec<i16> = Vec::new();
    let mut cumulative_samples: usize = 0;

    for (idx, part) in plan.utterances.into_iter().enumerate() {
        let part_text = part.request.text.as_str().to_owned();
        let mut res = engine
            .synthesize(part.request)
            .await
            .map_err(|e| e.to_string())?;
        prepend_silence(&mut res.pcm_i16, sample_rate, part.pause_before_ms)
            .map_err(|e| format!("failed to insert director silence: {e}"))?;

        let start_secs = cumulative_samples as f64 / f64::from(sample_rate);
        cumulative_samples = cumulative_samples.saturating_add(res.pcm_i16.len());
        full_pcm.extend_from_slice(&res.pcm_i16);

        let mut pcm_bytes = Vec::with_capacity(res.pcm_i16.len().saturating_mul(2));
        for s in &res.pcm_i16 {
            pcm_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let pcm_b64 = BASE64.encode(&pcm_bytes);
        let chunk_evt = serde_json::json!({
            "event": "chunk",
            "pcmBase64": pcm_b64,
            "sampleRate": sample_rate,
            "utteranceIndex": idx + 1,
            "totalUtterances": total,
            "elapsedSecs": started.elapsed().as_secs_f64(),
            "startSecs": start_secs,
            "text": part_text,
        });
        if tx.send(chunk_evt).await.is_err() {
            return Err("client disconnected".to_owned());
        }
    }

    let wav_bytes = encode_wav_i16_bytes(&full_pcm, sample_rate)
        .map_err(|e| format!("failed to encode IndexTTS WAV: {e}"))?;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let duration_ms = ((full_pcm.len() as f64 / f64::from(sample_rate)) * 1000.0).round() as u64;
    let elapsed_ms = started.elapsed().as_millis() as u64;
    Ok((wav_bytes, sample_rate, duration_ms, elapsed_ms))
}

/// Annotates reading text with text-preserving `[[emo=...]]`, `[[temp=...]]`, `[[speed=...]]`,
/// and `[[pause=...]]` controls via DeepSeek (`index-tts-rs-director`).
///
/// # Errors
/// Returns an error string when no DeepSeek API key is configured or the provider request fails.
pub async fn annotate_script(
    input: &str,
    poetry: Option<bool>,
    api_key: Option<String>,
) -> Result<String, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("input text must not be empty".to_owned());
    }
    if trimmed.contains("[[") {
        return Err("input already contains [[...]] reading controls".to_owned());
    }
    let director = match api_key.filter(|k| !k.trim().is_empty()) {
        Some(key) => Director::new(DirectorConfig::default(), SecretString::from(key))
            .map_err(|e| e.to_string())?,
        None => Director::from_env(DirectorConfig::default()).map_err(|e| e.to_string())?,
    };
    let is_poetry = poetry.unwrap_or_else(|| trimmed.contains("\n\n"));
    director
        .annotate(trimmed, is_poetry)
        .await
        .map_err(|e| e.to_string())
}

fn parse_indextts_language(raw: Option<&str>, text: &str) -> Result<Language, String> {
    let Some(code) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(infer_language(text));
    };
    let lower = code.to_ascii_lowercase();
    match lower.as_str() {
        "auto" => Ok(infer_language(text)),
        "english" => Ok(Language::En),
        "chinese" | "zh-cn" => Ok(Language::Zh),
        _ => Language::from_str(&lower)
            .map_err(|e| format!("invalid IndexTTS language `{code}`: {e}")),
    }
}

fn infer_language(text: &str) -> Language {
    let has_cjk = text
        .chars()
        .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c));
    if has_cjk { Language::Zh } else { Language::En }
}
