//! Realtime speech-in chat, classifier decision, and embedding CLI commands.
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::PathBuf,
};

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};

use super::trim_base;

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
