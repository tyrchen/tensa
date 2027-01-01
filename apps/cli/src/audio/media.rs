//! Async media generation CLI commands (`tensa music`, `video`, `image`, `svg`) and job polling.
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::PathBuf,
};

use anyhow::{Context, Result, bail};
use base64::Engine as _;

use super::trim_base;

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
