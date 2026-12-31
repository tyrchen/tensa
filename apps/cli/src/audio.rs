//! Audio CLI commands (`tensa asr` and `tensa tts`) talking to the unified `tensa serve`
//! daemon's `/v1/audio/*` endpoints (`clade:RFC-109`).

use std::{
    io::{self, Write},
    path::PathBuf,
};

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use reqwest::multipart::{Form, Part};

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

fn trim_base(url: &str) -> &str {
    url.trim_end_matches('/')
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

/// Options for `tensa music`.
#[derive(Debug)]
pub struct MusicCliOptions {
    pub url: String,
    pub prompt: Option<String>,
    pub preset: Option<String>,
    pub list_presets: bool,
    pub lyrics: Option<String>,
    pub duration: Option<u16>,
    pub bpm: Option<u16>,
    pub seed: Option<u64>,
    pub model: Option<String>,
    pub keep_alive: Option<String>,
    pub output: PathBuf,
}

/// Runs `tensa music` against `/v1/music/presets` or `/v1/music/generations` + `/v1/jobs/{id}` +
/// `/v1/artifacts/{id}`.
pub async fn run_music(opts: MusicCliOptions) -> Result<()> {
    let client = reqwest::Client::new();
    let base = trim_base(&opts.url);

    if opts.list_presets {
        let url = format!("{base}/v1/music/presets");
        let resp = client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("failed to connect to {url}"))?;
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.context("failed to parse presets JSON")?;
        if !status.is_success() {
            bail!("failed to list music presets ({status}): {body}");
        }
        let mut out = io::stdout().lock();
        writeln!(out, "Built-in ACE-Music presets:")?;
        if let Some(presets) = body.get("presets").and_then(|v| v.as_array()) {
            for p in presets {
                let id = p.get("id").and_then(|v| v.as_str()).unwrap_or("-");
                let label = p.get("label").and_then(|v| v.as_str()).unwrap_or("-");
                let bpm = p.get("defaultBpm").and_then(|v| v.as_u64()).unwrap_or(0);
                let dur = p
                    .get("defaultDurationSecs")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                writeln!(out, "  {id:<20} {bpm:>3} BPM  {dur:>3}s  {label}")?;
            }
        }
        return Ok(());
    }

    if opts.prompt.as_deref().is_none_or(|s| s.trim().is_empty())
        && opts.preset.as_deref().is_none_or(|s| s.trim().is_empty())
    {
        bail!("provide a music PROMPT or `--preset <id>` (or `--list-presets`)");
    }

    let payload = serde_json::json!({
        "model": opts.model,
        "prompt": opts.prompt,
        "preset": opts.preset,
        "lyrics": opts.lyrics,
        "durationSecs": opts.duration,
        "bpm": opts.bpm,
        "seed": opts.seed,
    });
    let url = format!("{base}/v1/music/generations");
    let mut req = client.post(&url).json(&payload);
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("x-tensa-keep-alive", ka);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to connect to {url}"))?;
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.context("failed to parse job JSON")?;
    if !status.is_success() {
        bail!("music generation request failed ({status}): {body}");
    }
    let job_id = body
        .get("id")
        .and_then(|v| v.as_str())
        .context("missing job `id` in response")?
        .to_owned();

    poll_job_and_download(&client, base, &job_id, "music", &opts.output).await
}

/// Options for `tensa video`.
#[derive(Debug)]
pub struct VideoCliOptions {
    pub url: String,
    pub prompt: String,
    pub quality: String,
    pub frames: usize,
    pub fps: Option<f32>,
    pub events: Vec<String>,
    pub stream_playback: bool,
    pub context_noise: Option<f32>,
    pub seed: u64,
    pub no_audio: bool,
    pub image: Option<PathBuf>,
    pub last_image: Option<PathBuf>,
    pub loop_image: bool,
    pub conditioning_strength: Option<f32>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub negative_prompt: Option<String>,
    pub shift: Option<f32>,
    pub model: Option<String>,
    pub keep_alive: Option<String>,
    pub output: PathBuf,
}

/// Runs `tensa video` against `/v1/videos/generations` + `/v1/jobs/{id}` + `/v1/artifacts/{id}`.
pub async fn run_video(opts: VideoCliOptions) -> Result<()> {
    let client = reqwest::Client::new();
    let base = trim_base(&opts.url);
    let image_b64 = match opts.image {
        Some(ref path) => {
            let bytes = tokio::fs::read(path)
                .await
                .with_context(|| format!("failed to read first-frame image {}", path.display()))?;
            Some(base64::engine::general_purpose::STANDARD.encode(bytes))
        }
        None => None,
    };
    let last_image_b64 = match opts.last_image {
        Some(ref path) => {
            let bytes = tokio::fs::read(path)
                .await
                .with_context(|| format!("failed to read last-frame image {}", path.display()))?;
            Some(base64::engine::general_purpose::STANDARD.encode(bytes))
        }
        None => None,
    };
    let mut payload = serde_json::json!({
        "model": opts.model,
        "prompt": opts.prompt,
        "quality": opts.quality,
        "numFrames": opts.frames,
        "seed": opts.seed,
        "enableAudio": !opts.no_audio,
    });
    if let Some(obj) = payload.as_object_mut() {
        if let Some(fps) = opts.fps {
            obj.insert("frameRate".to_owned(), serde_json::json!(fps));
        }
        if !opts.events.is_empty() {
            obj.insert("events".to_owned(), serde_json::json!(opts.events));
        }
        if opts.stream_playback {
            obj.insert("streamPlayback".to_owned(), serde_json::Value::Bool(true));
        }
        if let Some(cn) = opts.context_noise {
            obj.insert("contextNoise".to_owned(), serde_json::json!(cn));
        }
        if let Some(img) = image_b64 {
            obj.insert("image".to_owned(), serde_json::Value::String(img));
        }
        if let Some(img) = last_image_b64 {
            obj.insert("lastImage".to_owned(), serde_json::Value::String(img));
        }
        if opts.loop_image {
            obj.insert("loopImage".to_owned(), serde_json::Value::Bool(true));
        }
        if let Some(s) = opts.conditioning_strength {
            obj.insert("conditioningStrength".to_owned(), serde_json::json!(s));
        }
        if let Some(w) = opts.width {
            obj.insert("width".to_owned(), serde_json::json!(w));
        }
        if let Some(h) = opts.height {
            obj.insert("height".to_owned(), serde_json::json!(h));
        }
        if let Some(steps) = opts.steps {
            obj.insert("steps".to_owned(), serde_json::json!(steps));
        }
        if let Some(gs) = opts.guidance_scale {
            obj.insert("guidanceScale".to_owned(), serde_json::json!(gs));
        }
        if let Some(ref neg) = opts.negative_prompt {
            obj.insert(
                "negativePrompt".to_owned(),
                serde_json::Value::String(neg.clone()),
            );
        }
        if let Some(shift) = opts.shift {
            obj.insert("shift".to_owned(), serde_json::json!(shift));
        }
    }
    let url = format!("{base}/v1/videos/generations");
    let mut req = client.post(&url).json(&payload);
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("x-tensa-keep-alive", ka);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to connect to {url}"))?;
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.context("failed to parse job JSON")?;
    if !status.is_success() {
        bail!("video generation request failed ({status}): {body}");
    }
    let job_id = body
        .get("id")
        .and_then(|v| v.as_str())
        .context("missing job `id` in response")?
        .to_owned();

    poll_job_and_download(&client, base, &job_id, "video", &opts.output).await
}

/// Options for `tensa image`.
#[derive(Debug)]
pub struct ImageCliOptions {
    pub url: String,
    pub prompt: String,
    pub size: String,
    pub steps: usize,
    pub seed: u64,
    pub loras: Vec<String>,
    pub model: Option<String>,
    pub keep_alive: Option<String>,
    pub output: PathBuf,
}

/// Runs `tensa image` against `/v1/images/generations`.
pub async fn run_image(opts: ImageCliOptions) -> Result<()> {
    let client = reqwest::Client::new();
    let base = trim_base(&opts.url);
    let mut lora_specs = Vec::with_capacity(opts.loras.len());
    for raw in &opts.loras {
        let (path, scale) = match raw.rsplit_once(':') {
            Some((p, s)) if s.parse::<f32>().is_ok() => (p, s.parse::<f32>().unwrap_or(1.0)),
            _ => (raw.as_str(), 1.0_f32),
        };
        lora_specs.push(serde_json::json!({ "path": path, "scale": scale }));
    }
    let payload = serde_json::json!({
        "model": opts.model,
        "prompt": opts.prompt,
        "size": opts.size,
        "steps": opts.steps,
        "seed": opts.seed,
        "loras": lora_specs,
        "responseFormat": "b64_json",
    });
    let url = format!("{base}/v1/images/generations");
    let mut req = client.post(&url).json(&payload);
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("x-tensa-keep-alive", ka);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to connect to {url}"))?;
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.context("failed to parse image JSON")?;
    if !status.is_success() {
        bail!("image generation failed ({status}): {body}");
    }
    let b64 = body
        .pointer("/data/0/b64_json")
        .and_then(|v| v.as_str())
        .context("missing data[0].b64_json in image response")?;
    let png = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .context("invalid base64 PNG in image response")?;
    tokio::fs::write(&opts.output, &png)
        .await
        .with_context(|| format!("failed writing {}", opts.output.display()))?;
    Ok(())
}

/// Options for `tensa svg`.
#[derive(Debug)]
pub struct SvgCliOptions {
    pub url: String,
    pub image: PathBuf,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub seed: Option<u64>,
    pub model: Option<String>,
    pub keep_alive: Option<String>,
    pub output: PathBuf,
}

/// Runs `tensa svg` against `/v1/svg/vectorize` + `/v1/jobs/{id}` + `/v1/artifacts/{id}`.
pub async fn run_svg(opts: SvgCliOptions) -> Result<()> {
    let client = reqwest::Client::new();
    let base = trim_base(&opts.url);
    let img_bytes = tokio::fs::read(&opts.image)
        .await
        .with_context(|| format!("failed to read input image {}", opts.image.display()))?;
    let file_name = opts
        .image
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("image.png")
        .to_owned();
    let mime = mime_guess::from_path(&opts.image)
        .first_or_octet_stream()
        .to_string();

    let mut form = reqwest::multipart::Form::new().part(
        "image",
        reqwest::multipart::Part::bytes(img_bytes)
            .file_name(file_name)
            .mime_str(&mime)
            .context("invalid image MIME type")?,
    );
    if let Some(ref m) = opts.model {
        form = form.text("model", m.clone());
    }
    if let Some(max_toks) = opts.max_tokens {
        form = form.text("maxTokens", max_toks.to_string());
    }
    if let Some(temp) = opts.temperature {
        form = form.text("temperature", temp.to_string());
    }
    if let Some(p) = opts.top_p {
        form = form.text("topP", p.to_string());
    }
    if let Some(seed) = opts.seed {
        form = form.text("seed", seed.to_string());
    }

    let url = format!("{base}/v1/svg/vectorize");
    let mut req = client.post(&url).multipart(form);
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("x-tensa-keep-alive", ka);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to connect to {url}"))?;
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.context("failed to parse job JSON")?;
    if !status.is_success() {
        bail!("SVG vectorization request failed ({status}): {body}");
    }
    let job_id = body
        .get("id")
        .and_then(|v| v.as_str())
        .context("missing job `id` in response")?
        .to_owned();

    poll_job_and_download(&client, base, &job_id, "svg", &opts.output).await
}

/// Polls `/v1/jobs/{job_id}` until terminal completion and downloads the generated artifact to
/// `output`.
pub async fn poll_job_and_download(
    client: &reqwest::Client,
    base: &str,
    job_id: &str,
    label: &str,
    output: &std::path::Path,
) -> Result<()> {
    let mut last_stage = String::new();
    let artifact_id = loop {
        let poll_url = format!("{base}/v1/jobs/{job_id}");
        let job: serde_json::Value = client
            .get(&poll_url)
            .send()
            .await
            .with_context(|| format!("failed to poll {poll_url}"))?
            .json()
            .await
            .context("failed to parse job status")?;
        let state = job
            .get("state")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let stage = job.get("stage").and_then(|v| v.as_str()).unwrap_or("");
        let progress = job.get("progress").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if stage != last_stage {
            let mut out = io::stderr().lock();
            let _ = writeln!(out, "[{:>3.0}%] {state}: {stage}", progress * 100.0);
            last_stage = stage.to_owned();
        }
        match state {
            "completed" => {
                break job
                    .get("artifactId")
                    .and_then(|v| v.as_str())
                    .with_context(|| format!("completed {label} job missing `artifactId`"))?
                    .to_owned();
            }
            "failed" => {
                let err = job
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown error");
                bail!("{label} generation failed: {err}");
            }
            "cancelled" => bail!("{label} generation cancelled"),
            _ => tokio::time::sleep(std::time::Duration::from_millis(400)).await,
        }
    };

    let art_url = format!("{base}/v1/artifacts/{artifact_id}");
    let bytes = client
        .get(&art_url)
        .send()
        .await
        .with_context(|| format!("failed to download {art_url}"))?
        .bytes()
        .await
        .with_context(|| format!("failed to read {label} artifact"))?;
    tokio::fs::write(output, &bytes)
        .await
        .with_context(|| format!("failed to write {}", output.display()))?;

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Saved {} ({:.1} KiB, artifact {artifact_id})",
        output.display(),
        bytes.len() as f64 / 1024.0
    )?;
    Ok(())
}

/// Options for `tensa realtime` multimodal speech-in chat via `POST /v1/realtime/chat`.
#[derive(Debug)]
pub struct RealtimeCliOptions {
    pub url: String,
    pub wav: Option<PathBuf>,
    pub prompt: Option<String>,
    pub system: String,
    pub enable_thinking: bool,
    pub max_tokens: usize,
    pub keep_alive: Option<String>,
}

/// Runs `tensa realtime` against `POST /v1/realtime/chat` (`clade:RFC-134`).
pub async fn run_realtime(opts: RealtimeCliOptions) -> Result<()> {
    if opts.wav.is_none() && opts.prompt.as_deref().is_none_or(|s| s.trim().is_empty()) {
        bail!("provide either `--wav <audio.wav>` or a text prompt");
    }

    let mut content_parts = Vec::new();
    if let Some(wav_path) = &opts.wav {
        let bytes = tokio::fs::read(wav_path)
            .await
            .with_context(|| format!("failed to read WAV file {}", wav_path.display()))?;
        content_parts.push(serde_json::json!({
            "type": "input_audio",
            "input_audio": {
                "data": BASE64.encode(&bytes),
                "format": "wav",
            }
        }));
    }
    if let Some(text) = &opts.prompt
        && !text.trim().is_empty()
    {
        content_parts.push(serde_json::json!({
            "type": "text",
            "text": text.trim(),
        }));
    }

    let payload = serde_json::json!({
        "messages": [
            { "role": "system", "content": opts.system },
            { "role": "user", "content": content_parts },
        ],
        "enable_thinking": opts.enable_thinking,
        "max_tokens": opts.max_tokens,
    });

    let endpoint = format!("{}/v1/realtime/chat", trim_base(&opts.url));
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .context("failed to initialize HTTP client")?;
    let mut req = client.post(&endpoint).json(&payload);
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("X-Tensa-Keep-Alive", ka);
    }

    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to contact {endpoint} (is `tensa serve` running?)"))?;
    let status = resp.status();
    let body: serde_json::Value = resp
        .json()
        .await
        .context("failed to parse /v1/realtime/chat response JSON")?;
    if !status.is_success() {
        let err = body
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("request failed");
        bail!("POST /v1/realtime/chat failed ({status}): {err}");
    }

    if let Some(reasoning) = body.get("reasoning_content").and_then(|v| v.as_str())
        && !reasoning.trim().is_empty()
    {
        let mut err_out = io::stderr().lock();
        writeln!(err_out, "<think>\n{}\n</think>\n", reasoning.trim())?;
    }

    let mut out = io::stdout().lock();
    if let Some(content) = body.get("content").and_then(|v| v.as_str())
        && !content.trim().is_empty()
    {
        writeln!(out, "{}", content.trim())?;
    }
    if let Some(calls) = body.get("tool_calls").and_then(|v| v.as_array())
        && !calls.is_empty()
    {
        for call in calls {
            writeln!(out, "[tool_call] {call}")?;
        }
    }
    Ok(())
}

/// Options for `tensa decide` (`POST /v1/decide`, `clade:RFC-135`).
#[derive(Debug)]
pub struct DecideCliOptions {
    pub url: String,
    pub state: Option<String>,
    pub images: Vec<PathBuf>,
    pub nouls: Vec<String>,
    pub choices: Vec<String>,
    pub scores: Vec<String>,
    pub json_file: Option<PathBuf>,
    pub model: Option<String>,
    pub keep_alive: Option<String>,
    pub json_output: bool,
}

/// Runs `tensa decide` against `POST /v1/decide` (`clade:RFC-135`).
pub async fn run_decide(opts: DecideCliOptions) -> Result<()> {
    let payload: serde_json::Value = if let Some(ref json_path) = opts.json_file {
        let raw = tokio::fs::read_to_string(json_path)
            .await
            .with_context(|| format!("failed to read JSON request {}", json_path.display()))?;
        let mut val: serde_json::Value =
            serde_json::from_str(&raw).context("invalid JSON request payload")?;
        if let Some(ref m) = opts.model
            && let Some(obj) = val.as_object_mut()
        {
            obj.insert("model".to_owned(), serde_json::Value::String(m.clone()));
        }
        val
    } else {
        let mut questions = serde_json::Map::new();
        for (i, instr) in opts.nouls.iter().enumerate() {
            questions.insert(
                format!("noul_{i}"),
                serde_json::json!({
                    "type": "noul",
                    "instructions": instr,
                }),
            );
        }
        for (i, spec) in opts.choices.iter().enumerate() {
            let Some((instr, raw_opts)) = spec.split_once('=') else {
                bail!("invalid --choice `{spec}` (expected `QUESTION=opt1,opt2,...`)");
            };
            let mut criteria = serde_json::Map::new();
            for item in raw_opts.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((name, desc)) = item.split_once(':') {
                    criteria.insert(
                        name.trim().to_owned(),
                        serde_json::Value::String(desc.trim().to_owned()),
                    );
                } else {
                    criteria.insert(item.to_owned(), serde_json::Value::Null);
                }
            }
            if criteria.len() < 2 {
                bail!("--choice `{spec}` requires at least 2 options");
            }
            questions.insert(
                format!("choice_{i}"),
                serde_json::json!({
                    "type": "choice",
                    "instructions": instr.trim(),
                    "criteria": criteria,
                }),
            );
        }
        for (i, spec) in opts.scores.iter().enumerate() {
            let Some((instr, raw_levels)) = spec.split_once('=') else {
                bail!("invalid --score `{spec}` (expected `QUESTION=low,mid,high`)");
            };
            let levels: Vec<String> = raw_levels
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
            if levels.len() < 2 || levels.len() > 10 {
                bail!("--score `{spec}` requires 2..=10 levels");
            }
            questions.insert(
                format!("score_{i}"),
                serde_json::json!({
                    "type": "score",
                    "instructions": instr.trim(),
                    "criteria": levels,
                }),
            );
        }
        if questions.is_empty() {
            bail!("provide at least one --noul, --choice, --score, or --json <file>");
        }
        let mut obj = serde_json::Map::new();
        obj.insert(
            "state".to_owned(),
            serde_json::Value::String(opts.state.unwrap_or_default()),
        );
        if !opts.images.is_empty() {
            let mut encoded_imgs = Vec::with_capacity(opts.images.len());
            for img_path in &opts.images {
                let bytes = tokio::fs::read(img_path)
                    .await
                    .with_context(|| format!("failed to read image {}", img_path.display()))?;
                encoded_imgs.push(serde_json::Value::String(
                    base64::engine::general_purpose::STANDARD.encode(&bytes),
                ));
            }
            obj.insert("images".to_owned(), serde_json::Value::Array(encoded_imgs));
        }
        obj.insert("questions".to_owned(), serde_json::Value::Object(questions));
        if let Some(m) = opts.model {
            obj.insert("model".to_owned(), serde_json::Value::String(m));
        }
        serde_json::Value::Object(obj)
    };

    let endpoint = format!("{}/v1/decide", trim_base(&opts.url));
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .context("failed to initialize HTTP client")?;
    let mut req = client.post(&endpoint).json(&payload);
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("X-Tensa-Keep-Alive", ka);
    }

    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to contact {endpoint} (is `tensa serve` running?)"))?;
    let status = resp.status();
    let raw_body = resp
        .text()
        .await
        .context("failed to read /v1/decide response body")?;
    let parsed: Option<serde_json::Value> = serde_json::from_str(&raw_body).ok();
    if !status.is_success() {
        let err = parsed
            .as_ref()
            .and_then(|body| {
                body.pointer("/error/message")
                    .and_then(|v| v.as_str())
                    .or_else(|| body.get("error").and_then(|v| v.as_str()))
            })
            .map(str::to_owned)
            .unwrap_or_else(|| {
                let trimmed = raw_body.trim();
                if trimmed.is_empty() {
                    "empty response body (is a Strands Decider v2 model cached?)".to_owned()
                } else {
                    trimmed.to_owned()
                }
            });
        bail!("POST /v1/decide failed ({status}): {err}");
    }
    let body = parsed
        .ok_or_else(|| anyhow::anyhow!("failed to parse /v1/decide response JSON: {raw_body}"))?;

    let mut out = io::stdout().lock();
    if opts.json_output {
        writeln!(out, "{}", serde_json::to_string_pretty(&body)?)?;
        return Ok(());
    }

    if let Some(answers) = body.get("answers").and_then(|v| v.as_object()) {
        for (name, ans) in answers {
            let kind = ans.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "noul" => {
                    let p = ans.get("noul").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    writeln!(out, "{name} noul = {p:.4}")?;
                }
                "choice" => {
                    let ch = ans.get("choice").and_then(|v| v.as_str()).unwrap_or("");
                    let conf = ans
                        .get("confidence")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    writeln!(out, "{name} -> {ch} (confidence {conf:.4})")?;
                    if let Some(probs) = ans.get("probabilities").and_then(|v| v.as_object()) {
                        for (opt, pv) in probs {
                            writeln!(out, "    {opt:<24} {:.4}", pv.as_f64().unwrap_or(0.0))?;
                        }
                    }
                }
                "score" => {
                    let sc = ans.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let conf = ans
                        .get("confidence")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    writeln!(out, "{name} score = {sc:.4} (confidence {conf:.4})")?;
                    if let Some(probs) = ans.get("probabilities").and_then(|v| v.as_object()) {
                        let legend = ans.get("legend").and_then(|v| v.as_object());
                        for (lv, pv) in probs {
                            let label = legend
                                .and_then(|l| l.get(lv))
                                .and_then(|v| v.as_str())
                                .unwrap_or(lv);
                            writeln!(
                                out,
                                "    [{lv}] {label:<20} {:.4}",
                                pv.as_f64().unwrap_or(0.0)
                            )?;
                        }
                    }
                }
                _ => writeln!(out, "{name}: {ans}")?,
            }
        }
    }
    if let Some(usage) = body.get("usage") {
        let ms = usage
            .get("latency_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let toks = usage
            .get("total_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("strands-decider");
        writeln!(out, "\n[{model}] {toks} tokens in {ms:.2} ms")?;
    }
    Ok(())
}

/// Options for `tensa embed` (`POST /v1/embeddings`, `clade:DES-512`).
#[derive(Debug)]
pub struct EmbedCliOptions {
    pub url: String,
    pub inputs: Vec<String>,
    pub images: Vec<PathBuf>,
    pub model: Option<String>,
    pub dimensions: Option<usize>,
    pub task: Option<String>,
    pub title: Option<String>,
    pub encoding_format: String,
    pub no_normalize: bool,
    pub cosine: bool,
    pub keep_alive: Option<String>,
    pub raw: bool,
}

/// Runs `tensa embed` against `POST /v1/embeddings` (`clade:DES-512`).
pub async fn run_embed(opts: EmbedCliOptions) -> Result<()> {
    if opts.inputs.is_empty() && opts.images.is_empty() {
        bail!("provide at least one text input or `--image <PATH>`");
    }

    let input_val: serde_json::Value = if opts.images.is_empty() {
        if opts.inputs.len() == 1 {
            serde_json::Value::String(opts.inputs[0].clone())
        } else {
            serde_json::Value::Array(
                opts.inputs
                    .iter()
                    .cloned()
                    .map(serde_json::Value::String)
                    .collect(),
            )
        }
    } else {
        let mut parts: Vec<serde_json::Value> = Vec::new();
        for text in &opts.inputs {
            parts.push(serde_json::json!({ "type": "text", "text": text }));
        }
        for img_path in &opts.images {
            let bytes = tokio::fs::read(img_path)
                .await
                .with_context(|| format!("failed to read image {}", img_path.display()))?;
            let mime = mime_guess::from_path(img_path)
                .first_raw()
                .unwrap_or("image/png");
            let data_uri = format!(
                "data:{mime};base64,{}",
                base64::engine::general_purpose::STANDARD.encode(&bytes)
            );
            parts.push(serde_json::json!({
                "type": "image_url",
                "image_url": { "url": data_uri },
            }));
        }
        serde_json::Value::Array(parts)
    };

    let mut payload = serde_json::Map::new();
    payload.insert("input".to_owned(), input_val);
    if let Some(ref model) = opts.model {
        payload.insert("model".to_owned(), serde_json::Value::String(model.clone()));
    }
    if let Some(dim) = opts.dimensions {
        payload.insert("dimensions".to_owned(), serde_json::json!(dim));
    }
    if let Some(ref task) = opts.task {
        payload.insert("task".to_owned(), serde_json::Value::String(task.clone()));
    }
    if let Some(ref title) = opts.title {
        payload.insert("title".to_owned(), serde_json::Value::String(title.clone()));
    }
    if opts.encoding_format != "float" {
        payload.insert(
            "encoding_format".to_owned(),
            serde_json::Value::String(opts.encoding_format.clone()),
        );
    }
    if opts.no_normalize {
        payload.insert("normalize".to_owned(), serde_json::Value::Bool(false));
    }

    let endpoint = format!("{}/v1/embeddings", opts.url.trim_end_matches('/'));
    let client = reqwest::Client::new();
    let mut req = client
        .post(&endpoint)
        .json(&serde_json::Value::Object(payload));
    if let Some(ref ka) = opts.keep_alive {
        req = req.header("x-tensa-keep-alive", ka);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to connect to tensa daemon at {}", opts.url))?;
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.context("invalid JSON response")?;
    if !status.is_success() {
        let msg = body
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown error");
        bail!("embedding request failed (HTTP {status}): {msg}");
    }

    let mut out = std::io::stdout().lock();
    if opts.raw {
        writeln!(out, "{}", serde_json::to_string_pretty(&body)?)?;
        return Ok(());
    }

    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("embeddinggemma-2");
    let tokens = body
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let data = body
        .get("data")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut float_vecs: Vec<Vec<f32>> = Vec::new();
    for item in data {
        let idx = item.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
        if let Some(arr) = item.get("embedding").and_then(|v| v.as_array()) {
            #[allow(clippy::cast_possible_truncation)]
            let vec: Vec<f32> = arr
                .iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect();
            let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
            let preview: Vec<String> = vec.iter().take(6).map(|x| format!("{x:+.4}")).collect();
            writeln!(
                out,
                "[{idx}] dim={} norm={norm:.4} [{} ...]",
                vec.len(),
                preview.join(", ")
            )?;
            float_vecs.push(vec);
        } else if let Some(b64) = item.get("embedding").and_then(|v| v.as_str()) {
            let preview: String = b64.chars().take(48).collect();
            writeln!(out, "[{idx}] base64 ({} chars): {preview}...", b64.len())?;
        }
    }

    if opts.cosine && float_vecs.len() >= 2 {
        writeln!(out, "\nCosine similarity matrix:")?;
        for i in 0..float_vecs.len() {
            let mut row = Vec::with_capacity(float_vecs.len());
            for j in 0..float_vecs.len() {
                let mut dot = 0.0_f64;
                let mut na = 0.0_f64;
                let mut nb = 0.0_f64;
                for (&a, &b) in float_vecs[i].iter().zip(float_vecs[j].iter()) {
                    dot += f64::from(a) * f64::from(b);
                    na += f64::from(a) * f64::from(a);
                    nb += f64::from(b) * f64::from(b);
                }
                let denom = (na * nb).sqrt();
                let sim = if denom > 1e-12 { dot / denom } else { 0.0 };
                row.push(format!("{sim:+.4}"));
            }
            writeln!(out, "  [{i}] {}", row.join("  "))?;
        }
    }

    writeln!(
        out,
        "\n[{model}] {} item(s), {tokens} prompt tokens",
        data.len()
    )?;
    Ok(())
}
