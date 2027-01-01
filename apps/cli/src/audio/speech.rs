//! Speech CLI commands (`tensa asr` and `tensa tts`).
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::PathBuf,
};

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use reqwest::multipart::{Form, Part};

use super::trim_base;

/// Options for `tensa asr`.
#[derive(Debug)]
pub struct AsrCliOptions {
    pub url: String,
    pub audio: PathBuf,
    pub model: Option<String>,
    pub language: Option<String>,
    pub format: String,
    pub verbatim: bool,
    pub timestamps: bool,
    pub dual: bool,
    pub align_text: Option<String>,
    pub keep_alive: Option<String>,
    pub output: Option<PathBuf>,
}

/// Options for `tensa tts`.
#[derive(Debug)]
pub struct TtsCliOptions {
    pub url: String,
    pub text: Option<String>,
    pub list_voices: bool,
    pub model: Option<String>,
    pub voice: Option<String>,
    pub instruct: Option<String>,
    pub ref_audio: Option<PathBuf>,
    pub prompt_audio: Option<PathBuf>,
    pub prompt_text: Option<String>,
    pub speed: f32,
    pub pitch: f32,
    pub emo: Option<String>,
    pub emo_alpha: Option<f32>,
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub language: Option<String>,
    pub format: String,
    pub keep_alive: Option<String>,
    pub output: PathBuf,
}

/// Parses an 8-class emotion spec (`happy:0.6,calm:0.2` or 8 comma-separated floats in
/// `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]` order).
fn parse_emo_spec(raw: &str) -> Result<[f32; 8]> {
    let trimmed = raw.trim();
    let mut vec = [0.0f32; 8];
    if trimmed.contains(':') {
        for part in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let Some((key, val_str)) = part.split_once(':') else {
                bail!("invalid emotion entry `{part}` (expected `name:weight`)");
            };
            let weight: f32 = val_str
                .trim()
                .parse()
                .with_context(|| format!("invalid emotion weight `{val_str}`"))?;
            if !(0.0..=1.0).contains(&weight) {
                bail!("emotion `{key}` weight {weight} must be in 0.0..=1.0");
            }
            let idx = match key.trim().to_ascii_lowercase().as_str() {
                "happy" => 0,
                "angry" => 1,
                "sad" => 2,
                "afraid" => 3,
                "disgusted" => 4,
                "melancholic" => 5,
                "surprised" => 6,
                "calm" => 7,
                other => {
                    bail!(
                        "unknown emotion `{other}` (expected one of happy, angry, sad, afraid, \
                         disgusted, melancholic, surprised, calm)"
                    );
                }
            };
            vec[idx] = weight;
        }
        return Ok(vec);
    }
    let nums: Vec<f32> = trimmed
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<std::result::Result<_, _>>()
        .with_context(|| format!("invalid emotion vector `{raw}`"))?;
    if nums.len() != 8 {
        bail!(
            "emotion vector must have 8 floats or `name:weight` pairs, got {} entries",
            nums.len()
        );
    }
    for (i, &w) in nums.iter().enumerate() {
        if !(0.0..=1.0).contains(&w) {
            bail!("emotion weight at index {i} ({w}) must be in 0.0..=1.0");
        }
        vec[i] = w;
    }
    Ok(vec)
}

/// Runs `tensa asr` against `/v1/audio/transcriptions`, `/v1/audio/transcribe/dual`, or
/// `/v1/audio/align`.
pub async fn run_asr(opts: AsrCliOptions) -> Result<()> {
    let bytes = tokio::fs::read(&opts.audio)
        .await
        .with_context(|| format!("failed to read audio file {}", opts.audio.display()))?;
    let filename = opts
        .audio
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("audio.wav")
        .to_owned();

    let client = reqwest::Client::new();
    let endpoint = if opts.align_text.is_some() {
        format!("{}/v1/audio/align", trim_base(&opts.url))
    } else if opts.dual {
        format!("{}/v1/audio/transcribe/dual", trim_base(&opts.url))
    } else {
        format!("{}/v1/audio/transcriptions", trim_base(&opts.url))
    };

    let mut form = Form::new().part("file", Part::bytes(bytes).file_name(filename));
    if let Some(ref model) = opts.model {
        form = form.text("model", model.clone());
    }
    if let Some(ref lang) = opts.language {
        form = form.text("language", lang.clone());
    }
    if let Some(ref text) = opts.align_text {
        form = form.text("text", text.clone());
    } else if opts.dual {
        form = form.text("timestamps", if opts.timestamps { "true" } else { "false" });
    } else {
        form = form.text("response_format", opts.format.clone());
        if opts.verbatim {
            form = form.text("mode", "verbatim");
        }
        if opts.timestamps {
            form = form.text("timestamps", "true");
        }
    }

    let mut req = client.post(&endpoint).multipart(form);
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("x-tensa-keep-alive", ka);
    }

    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to connect to {endpoint}"))?;
    let status = resp.status();
    let body = resp.text().await.context("failed to read ASR response")?;
    if !status.is_success() {
        bail!("ASR request failed ({status}): {body}");
    }

    let formatted = if opts.align_text.is_some()
        || opts.dual
        || matches!(opts.format.as_str(), "json" | "verbose_json")
    {
        serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|v| serde_json::to_string_pretty(&v).ok())
            .unwrap_or(body)
    } else {
        body
    };

    if let Some(out_path) = opts.output {
        tokio::fs::write(&out_path, formatted.as_bytes())
            .await
            .with_context(|| format!("failed to write {}", out_path.display()))?;
        let mut out = io::stdout().lock();
        writeln!(out, "Saved transcription to {}", out_path.display())?;
    } else {
        let mut out = io::stdout().lock();
        writeln!(out, "{formatted}")?;
    }
    Ok(())
}

/// Runs `tensa tts` against `/v1/audio/voices` or `/v1/audio/speech`.
pub async fn run_tts(opts: TtsCliOptions) -> Result<()> {
    let client = reqwest::Client::new();
    let base = trim_base(&opts.url);

    if opts.list_voices {
        let url = format!("{base}/v1/audio/voices");
        let resp = client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("failed to connect to {url}"))?;
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.context("failed to parse voices JSON")?;
        if !status.is_success() {
            bail!("failed to list voices ({status}): {body}");
        }
        let mut out = io::stdout().lock();
        writeln!(out, "Built-in presets:")?;
        if let Some(presets) = body.get("presets").and_then(|v| v.as_array()) {
            for p in presets {
                let id = p.get("id").and_then(|v| v.as_str()).unwrap_or("-");
                let label = p.get("label").and_then(|v| v.as_str()).unwrap_or("-");
                let cat = p.get("category").and_then(|v| v.as_str()).unwrap_or("-");
                writeln!(out, "  {id:<20} [{cat:<12}] {label}")?;
            }
        }
        if let Some(voices) = body.get("voices").and_then(|v| v.as_array())
            && !voices.is_empty()
        {
            writeln!(out, "\nSaved VoxCPM cloned voices:")?;
            for v in voices {
                let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("-");
                let desc = v.get("description").and_then(|x| x.as_str()).unwrap_or("");
                writeln!(out, "  {name:<20} {desc}")?;
            }
        }
        if let Some(itts) = body.get("indexttsVoices").and_then(|v| v.as_array())
            && !itts.is_empty()
        {
            writeln!(out, "\nSaved IndexTTS (.itts_voice) profiles:")?;
            for v in itts {
                let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("-");
                let size_kb = v
                    .get("sizeBytes")
                    .and_then(|x| x.as_u64())
                    .map_or(0.0, |b| b as f64 / 1024.0);
                writeln!(out, "  {id:<20} ({size_kb:.1} KiB)")?;
            }
        }
        return Ok(());
    }

    let Some(text) = opts.text.filter(|t| !t.trim().is_empty()) else {
        bail!("missing text to synthesize (pass TEXT or `--list-voices`)");
    };

    let ref_audio_b64 = if let Some(ref path) = opts.ref_audio {
        let bytes = tokio::fs::read(path)
            .await
            .with_context(|| format!("failed to read reference audio {}", path.display()))?;
        Some(BASE64.encode(bytes))
    } else {
        None
    };
    let prompt_audio_b64 = if let Some(ref path) = opts.prompt_audio {
        let bytes = tokio::fs::read(path)
            .await
            .with_context(|| format!("failed to read prompt audio {}", path.display()))?;
        Some(BASE64.encode(bytes))
    } else {
        None
    };

    let emo_vector = match opts.emo.as_deref() {
        Some(spec) => Some(parse_emo_spec(spec)?),
        None => None,
    };

    let payload = serde_json::json!({
        "model": opts.model,
        "input": text,
        "voice": opts.voice,
        "instruct": opts.instruct,
        "speed": opts.speed,
        "pitchSemitones": opts.pitch,
        "emoVector": emo_vector,
        "emoAlpha": opts.emo_alpha,
        "temperature": opts.temperature,
        "topK": opts.top_k,
        "language": opts.language,
        "responseFormat": opts.format,
        "refAudioBase64": ref_audio_b64,
        "promptAudioBase64": prompt_audio_b64,
        "promptText": opts.prompt_text,
    });

    let url = format!("{base}/v1/audio/speech");
    let mut req = client.post(&url).json(&payload);
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("x-tensa-keep-alive", ka);
    }

    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to connect to {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        let err_text = resp.text().await.unwrap_or_default();
        bail!("TTS request failed ({status}): {err_text}");
    }

    let duration_ms = resp
        .headers()
        .get("x-tensa-duration-ms")
        .and_then(|v| v.to_str().ok())
        .map(ToOwned::to_owned);
    let artifact_id = resp
        .headers()
        .get("x-tensa-artifact-id")
        .and_then(|v| v.to_str().ok())
        .map(ToOwned::to_owned);

    let audio_bytes = resp
        .bytes()
        .await
        .context("failed to read TTS audio bytes")?;
    tokio::fs::write(&opts.output, &audio_bytes)
        .await
        .with_context(|| format!("failed to write {}", opts.output.display()))?;

    let mut out = io::stdout().lock();
    write!(
        out,
        "Saved {} ({:.1} KiB",
        opts.output.display(),
        audio_bytes.len() as f64 / 1024.0
    )?;
    if let Some(ms) = duration_ms {
        write!(out, ", {ms} ms audio")?;
    }
    if let Some(id) = artifact_id {
        write!(out, ", artifact {id}")?;
    }
    writeln!(out, ")")?;
    Ok(())
}
