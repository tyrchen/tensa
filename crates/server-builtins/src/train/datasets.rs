//! Guided Studio dataset & preset endpoints: `/v1/train/presets`, `/v1/train/preview`,
//! `/v1/train/clean`, and `/v1/train/synth`.
#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    path::{Path as FsPath, PathBuf},
    time::Duration,
};

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use tensa_lm_train::{
    clean_sft_dataset_to_jsonl, count_jsonl_examples, detect_dataset_kind, preview_dataset_samples,
};
use tensa_server::TensaServerState;
use uuid::Uuid;

use super::types::{MAX_INLINE_DATA_BYTES, TrainApiError, resolve_output_dir};
use crate::hf_hub::{HfDatasetPullOptions, HfDatasetSpec, resolve_or_download_hf_dataset};

// ---------------------------------------------------------------------------
// Guided Studio Endpoints: Presets, Dataset Preview, Side-by-Side Compare, Push
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TrainPresetInfo {
    id: &'static str,
    repo_id: &'static str,
    label: &'static str,
    params: &'static str,
    approx_vram_q4_gib: f32,
    approx_download_gib: f32,
    recommended: bool,
    cached: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    cached_path: Option<String>,
    summary: &'static str,
}

#[allow(clippy::disallowed_methods)]
pub(super) fn find_cached_hf_snapshot(repo_id: &str) -> Option<PathBuf> {
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })?;
    let snapshots = hub
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir() && p.join("config.json").is_file() && p.join("tokenizer.json").is_file()
        })
        .collect();
    dirs.sort();
    dirs.pop()
}

struct PresetSpec {
    id: &'static str,
    repo_id: &'static str,
    label: &'static str,
    params: &'static str,
    vram_q4_gib: f32,
    download_gib: f32,
    recommended: bool,
    summary: &'static str,
}

/// `GET /v1/train/presets` — lists curated single-GPU Causal LM presets with live local cache
/// detection so Studio users pick models by card instead of typing raw filesystem paths.
pub(super) async fn list_train_presets() -> Response {
    const SPECS: &[PresetSpec] = &[
        PresetSpec {
            id: "qwen3-1.7b",
            repo_id: "Qwen/Qwen3-1.7B",
            label: "Qwen3 1.7B",
            params: "1.7B",
            vram_q4_gib: 1.7,
            download_gib: 3.4,
            recommended: true,
            summary: "Best all-around balance of speed and accuracy for JSON extraction, \
                      classification, and domain tone.",
        },
        PresetSpec {
            id: "qwen3-0.6b",
            repo_id: "Qwen/Qwen3-0.6B",
            label: "Qwen3 0.6B",
            params: "0.6B",
            vram_q4_gib: 0.9,
            download_gib: 1.2,
            recommended: false,
            summary: "Fastest iteration on 8–16 GiB laptops; ideal for formatting, routing, and \
                      quick experiments.",
        },
        PresetSpec {
            id: "deepseek-r1-1.5b",
            repo_id: "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            label: "DeepSeek-R1 1.5B",
            params: "1.5B",
            vram_q4_gib: 1.6,
            download_gib: 3.1,
            recommended: false,
            summary: "Strong reasoning & step-by-step problem solving on a single GPU.",
        },
        PresetSpec {
            id: "qwen2.5-0.5b",
            repo_id: "Qwen/Qwen2.5-0.5B-Instruct",
            label: "Qwen2.5 0.5B Instruct",
            params: "0.5B",
            vram_q4_gib: 0.8,
            download_gib: 1.0,
            recommended: false,
            summary: "Ultra-lightweight instruction model for latency-sensitive edge tasks.",
        },
        PresetSpec {
            id: "gemma-3-1b",
            repo_id: "google/gemma-3-1b-it",
            label: "Gemma 3 1B",
            params: "1B",
            vram_q4_gib: 1.3,
            download_gib: 2.1,
            recommended: false,
            summary: "Google Gemma 3 compact instruction model (GeGLU, 4-norm).",
        },
        PresetSpec {
            id: "llama3-1b",
            repo_id: "meta-llama/Llama-3.2-1B-Instruct",
            label: "Llama 3.2 1B",
            params: "1.2B",
            vram_q4_gib: 1.4,
            download_gib: 2.5,
            recommended: false,
            summary: "Meta Llama 3.2 compact instruct backbone (requires HF gated access).",
        },
        PresetSpec {
            id: "gemma-2-2b",
            repo_id: "google/gemma-2-2b-it",
            label: "Gemma 2 2B",
            params: "2.6B",
            vram_q4_gib: 2.6,
            download_gib: 5.2,
            recommended: false,
            summary: "Higher-capacity Gemma 2 model for richer writing and multi-step \
                      instructions.",
        },
        PresetSpec {
            id: "gemma-3-4b",
            repo_id: "google/gemma-3-4b-it",
            label: "Gemma 3 4B",
            params: "4B",
            vram_q4_gib: 3.8,
            download_gib: 8.0,
            recommended: false,
            summary: "Strongest single-GPU preset for complex reasoning on 24 GiB+ memory.",
        },
    ];

    let presets: Vec<TrainPresetInfo> = SPECS
        .iter()
        .map(|s| {
            let cached_path = find_cached_hf_snapshot(s.repo_id).map(|p| p.display().to_string());
            TrainPresetInfo {
                id: s.id,
                repo_id: s.repo_id,
                label: s.label,
                params: s.params,
                approx_vram_q4_gib: s.vram_q4_gib,
                approx_download_gib: s.download_gib,
                recommended: s.recommended,
                cached: cached_path.is_some(),
                cached_path,
                summary: s.summary,
            }
        })
        .collect();

    let hf_token_configured = std::env::var("HF_TOKEN")
        .ok()
        .is_some_and(|t| !t.trim().is_empty());

    Json(serde_json::json!({
        "presets": presets,
        "hfTokenConfigured": hf_token_configured,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PreviewDatasetRequest {
    inline_data: Option<String>,
    inline_format: Option<String>,
    data_path: Option<String>,
    eval_data_path: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PreviewSampleRow {
    prompt: String,
    completion: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PreviewDatasetResponse {
    detected_kind: String,
    row_count: usize,
    duplicate_count: usize,
    empty_count: usize,
    leakage_count: usize,
    leakage_samples: Vec<String>,
    samples: Vec<PreviewSampleRow>,
    warnings: Vec<String>,
    ready: bool,
}

fn normalize_leakage_key(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn compute_prompt_leakage_against_path(
    train_prompt_keys: &HashSet<String>,
    eval_path: &FsPath,
) -> (usize, Vec<String>) {
    let Ok(ev_prev) = preview_dataset_samples(eval_path, 20) else {
        return (0, Vec::new());
    };
    let mut leaked = 0_usize;
    let mut snippets = Vec::new();
    for (p, _) in ev_prev.samples {
        let key = normalize_leakage_key(&p);
        if !key.is_empty() && train_prompt_keys.contains(&key) {
            leaked += 1;
            if snippets.len() < 5 {
                snippets.push(truncate_str_chars(&p, 90));
            }
        }
    }
    (leaked, snippets)
}

fn truncate_str_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_owned()
    } else {
        let head: String = trimmed.chars().take(max_chars).collect();
        format!("{head}...")
    }
}

fn extract_preview_pair_from_json(val: &serde_json::Value) -> Option<(String, String)> {
    let obj = val.as_object()?;
    if let Some(arr) = obj.get("messages").and_then(|v| v.as_array()) {
        let user = arr
            .iter()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        let asst = arr
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        return Some((user.to_owned(), asst.to_owned()));
    }
    if let Some(arr) = obj.get("conversations").and_then(|v| v.as_array()) {
        let user = arr
            .iter()
            .find(|m| {
                matches!(
                    m.get("from").and_then(|r| r.as_str()),
                    Some("human" | "user")
                )
            })
            .and_then(|m| m.get("value"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        let asst = arr
            .iter()
            .rev()
            .find(|m| {
                matches!(
                    m.get("from").and_then(|r| r.as_str()),
                    Some("gpt" | "assistant" | "model")
                )
            })
            .and_then(|m| m.get("value"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        return Some((user.to_owned(), asst.to_owned()));
    }
    if let (Some(inst), Some(out)) = (
        obj.get("instruction").and_then(|v| v.as_str()),
        obj.get("output").and_then(|v| v.as_str()),
    ) {
        let inp = obj.get("input").and_then(|v| v.as_str()).unwrap_or("");
        let prompt = if inp.trim().is_empty() {
            inst.to_owned()
        } else {
            format!("{inst}\n{inp}")
        };
        return Some((prompt, out.to_owned()));
    }
    if let (Some(p), Some(c)) = (
        obj.get("prompt")
            .or_else(|| obj.get("question"))
            .or_else(|| obj.get("user"))
            .and_then(|v| v.as_str()),
        obj.get("completion")
            .or_else(|| obj.get("answer"))
            .or_else(|| obj.get("chosen"))
            .or_else(|| obj.get("response"))
            .or_else(|| obj.get("output"))
            .or_else(|| obj.get("assistant"))
            .and_then(|v| v.as_str()),
    ) {
        return Some((p.to_owned(), c.to_owned()));
    }
    if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
        return Some(("(plain text)".to_owned(), t.to_owned()));
    }
    None
}

fn parse_simple_delimited(text: &str, delim: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut cell = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cell.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cell.push(ch);
            }
        } else if ch == '"' && cell.is_empty() {
            in_quotes = true;
        } else if ch == delim {
            row.push(std::mem::take(&mut cell));
        } else if ch == '\n' {
            if cell.ends_with('\r') {
                cell.pop();
            }
            row.push(std::mem::take(&mut cell));
            if row.iter().any(|c| !c.trim().is_empty()) {
                rows.push(std::mem::take(&mut row));
            } else {
                row.clear();
            }
        } else {
            cell.push(ch);
        }
    }
    if cell.ends_with('\r') {
        cell.pop();
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        if row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(row);
        }
    }
    rows
}

/// `POST /v1/train/preview` — zero-GPU instant dataset health check & sample preview for Studio
/// Step 1.
#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub(super) async fn preview_train_dataset(
    State(state): State<TensaServerState>,
    Json(req): Json<PreviewDatasetRequest>,
) -> Response {
    if req.inline_data.is_none() && req.data_path.is_none() {
        return TrainApiError::bad_request("provide either `inlineData` or `dataPath`")
            .into_response();
    }

    let resolved_eval_path = if let Some(ref ep) = req.eval_data_path
        && !ep.trim().is_empty()
    {
        let trimmed = ep.trim();
        if let Some(spec_res) = HfDatasetSpec::parse(trimmed)
            .map_err(|e| TrainApiError::bad_request(e.to_string()))
            .transpose()
        {
            match spec_res {
                Ok(spec) => {
                    let opts = HfDatasetPullOptions::from_env();
                    match resolve_or_download_hf_dataset(&spec, &opts).await {
                        Ok((dir, _)) => Some(dir),
                        Err(e) => {
                            return TrainApiError::bad_request(format!(
                                "failed to fetch eval dataset `{trimmed}`: {e}"
                            ))
                            .into_response();
                        }
                    }
                }
                Err(e) => return e.into_response(),
            }
        } else {
            match resolve_output_dir(
                trimmed,
                "evalDataPath",
                crate::train_manager(&state)
                    .config
                    .allowed_output_root
                    .as_deref(),
                true,
            ) {
                Ok(p) => Some(p),
                Err(e) => return e.into_response(),
            }
        }
    } else {
        None
    };

    if let Some(ref dp) = req.data_path {
        let trimmed = dp.trim();
        let resolved = if let Some(spec_res) = HfDatasetSpec::parse(trimmed)
            .map_err(|e| TrainApiError::bad_request(e.to_string()))
            .transpose()
        {
            match spec_res {
                Ok(spec) => {
                    let opts = HfDatasetPullOptions::from_env();
                    match resolve_or_download_hf_dataset(&spec, &opts).await {
                        Ok((dir, _)) => dir,
                        Err(e) => {
                            return TrainApiError::bad_request(format!(
                                "failed to fetch `{trimmed}`: {e}"
                            ))
                            .into_response();
                        }
                    }
                }
                Err(e) => return e.into_response(),
            }
        } else {
            match resolve_output_dir(
                trimmed,
                "dataPath",
                crate::train_manager(&state)
                    .config
                    .allowed_output_root
                    .as_deref(),
                true,
            ) {
                Ok(p) => p,
                Err(e) => return e.into_response(),
            }
        };

        let eval_path_clone = resolved_eval_path.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<PreviewDatasetResponse, String> {
            let kind = detect_dataset_kind(&resolved).map_err(|e| e.to_string())?;
            let (row_count, duplicate_count, raw_samples) =
                match preview_dataset_samples(&resolved, 20) {
                    Ok(v) => (v.total_rows, v.duplicate_count, v.samples),
                    Err(_) => (count_jsonl_examples(&resolved).unwrap_or(0), 0, Vec::new()),
                };
            let train_keys: HashSet<String> = raw_samples
                .iter()
                .map(|(p, _)| normalize_leakage_key(p))
                .filter(|k| !k.is_empty())
                .collect();
            let (leakage_count, leakage_samples) =
                eval_path_clone.as_deref().map_or((0, Vec::new()), |ep| {
                    compute_prompt_leakage_against_path(&train_keys, ep)
                });
            let samples: Vec<PreviewSampleRow> = raw_samples
                .into_iter()
                .take(3)
                .map(|(p, c)| PreviewSampleRow {
                    prompt: p.chars().take(180).collect(),
                    completion: c.chars().take(180).collect(),
                })
                .collect();
            let mut warnings = Vec::new();
            if row_count == 0 {
                warnings.push("Dataset appears to contain 0 readable examples.".to_owned());
            } else if row_count < 10 {
                warnings.push(format!(
                    "Only {row_count} examples found — 20+ examples give much stronger \
                     generalization."
                ));
            }
            if duplicate_count > 0 {
                warnings.push(format!(
                    "Detected {duplicate_count} duplicate row(s) in preview window — consider \
                     clicking Clean & Deduplicate or running `tensa data inspect --fix-out`."
                ));
            }
            if leakage_count > 0 {
                warnings.push(format!(
                    "DATA LEAKAGE: {leakage_count} eval prompt(s) overlap with training data!"
                ));
            }
            let kind_str = format!("{kind:?}").to_ascii_lowercase();
            Ok(PreviewDatasetResponse {
                detected_kind: kind_str,
                row_count,
                duplicate_count,
                empty_count: 0,
                leakage_count,
                leakage_samples,
                samples,
                warnings,
                ready: row_count > 0,
            })
        })
        .await;

        return match res {
            Ok(Ok(preview)) => Json(preview).into_response(),
            Ok(Err(e)) => TrainApiError::bad_request(e).into_response(),
            Err(e) => TrainApiError::internal(format!("preview task failed: {e}")).into_response(),
        };
    }

    let raw = req.inline_data.unwrap_or_default();
    if raw.len() > MAX_INLINE_DATA_BYTES {
        return TrainApiError::bad_request(format!(
            "`inlineData` exceeds {MAX_INLINE_DATA_BYTES} bytes"
        ))
        .into_response();
    }
    let fmt = req
        .inline_format
        .unwrap_or_else(|| "jsonl".to_owned())
        .trim()
        .to_ascii_lowercase();

    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut empty_count = 0_usize;
    let mut detected_kind = "sft".to_owned();

    if matches!(fmt.as_str(), "csv" | "tsv") {
        let delim = if fmt == "tsv" { '\t' } else { ',' };
        let rows = parse_simple_delimited(&raw, delim);
        if let Some((header, data_rows)) = rows.split_first() {
            let cols: Vec<String> = header
                .iter()
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
            if cols.iter().any(|c| c == "chosen") && cols.iter().any(|c| c == "rejected") {
                detected_kind = "dpo".to_owned();
            }
            let p_idx = cols
                .iter()
                .position(|c| {
                    matches!(
                        c.as_str(),
                        "prompt" | "question" | "instruction" | "user" | "input"
                    )
                })
                .unwrap_or(0);
            let c_idx = cols
                .iter()
                .position(|c| {
                    matches!(
                        c.as_str(),
                        "completion" | "answer" | "output" | "assistant" | "response" | "chosen"
                    )
                })
                .unwrap_or(1);
            for r in data_rows {
                let p = r.get(p_idx).cloned().unwrap_or_default();
                let c = r.get(c_idx).cloned().unwrap_or_default();
                if p.trim().is_empty() || c.trim().is_empty() {
                    empty_count += 1;
                } else {
                    pairs.push((p, c));
                }
            }
        }
    } else if matches!(fmt.as_str(), "md" | "txt") {
        detected_kind = "text_corpus".to_owned();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            pairs.push(("(document)".to_owned(), trimmed.to_owned()));
        }
    } else {
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(t) {
                if let Some(obj) = val.as_object() {
                    if obj.contains_key("chosen") && obj.contains_key("rejected") {
                        detected_kind = "dpo".to_owned();
                    } else if obj.contains_key("prompt")
                        && obj.contains_key("answer")
                        && !obj.contains_key("completion")
                    {
                        detected_kind = "grpo".to_owned();
                    }
                }
                if let Some((p, c)) = extract_preview_pair_from_json(&val) {
                    if c.trim().is_empty() {
                        empty_count += 1;
                    } else {
                        pairs.push((p, c));
                    }
                } else {
                    empty_count += 1;
                }
            } else {
                empty_count += 1;
            }
        }
    }

    let mut seen = HashSet::new();
    let mut duplicate_count = 0_usize;
    for (p, _) in &pairs {
        let key = normalize_leakage_key(p);
        if !key.is_empty() && !seen.insert(key) {
            duplicate_count += 1;
        }
    }
    let (leakage_count, leakage_samples) =
        resolved_eval_path.as_deref().map_or((0, Vec::new()), |ep| {
            compute_prompt_leakage_against_path(&seen, ep)
        });

    let mut warnings = Vec::new();
    if pairs.is_empty() {
        warnings.push(
            "No valid training rows detected — check column headers or JSON syntax.".to_owned(),
        );
    } else if pairs.len() < 10 {
        warnings.push(format!(
            "Only {} examples found — add 20+ examples for reliable held-out validation.",
            pairs.len()
        ));
    }
    if empty_count > 0 {
        warnings.push(format!(
            "{empty_count} row(s) had missing answers or malformed syntax and will be skipped."
        ));
    }
    if duplicate_count > 0 {
        warnings.push(format!(
            "{duplicate_count} duplicate prompt(s) detected — removing duplicates reduces \
             overfitting."
        ));
    }
    if leakage_count > 0 {
        warnings.push(format!(
            "DATA LEAKAGE: {leakage_count} eval prompt(s) overlap with training data — remove \
             leaked rows before trusting validation metrics."
        ));
    }

    let samples: Vec<PreviewSampleRow> = pairs
        .iter()
        .take(5)
        .map(|(p, c)| PreviewSampleRow {
            prompt: truncate_str_chars(p, 240),
            completion: truncate_str_chars(c, 240),
        })
        .collect();

    Json(PreviewDatasetResponse {
        detected_kind,
        row_count: pairs.len(),
        duplicate_count,
        empty_count,
        leakage_count,
        leakage_samples,
        samples,
        warnings,
        ready: !pairs.is_empty(),
    })
    .into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct CleanDatasetRequest {
    inline_data: Option<String>,
    inline_format: Option<String>,
    data_path: Option<String>,
}

/// `POST /v1/train/clean` — cleans and canonically deduplicates an inline dataset (or local
/// `.parquet`/`.csv`/`.tsv`/`.jsonl` file) into ready-to-train JSONL for Studio Step 1.
#[allow(clippy::disallowed_methods)]
pub(super) async fn clean_train_dataset(
    State(state): State<TensaServerState>,
    Json(req): Json<CleanDatasetRequest>,
) -> Response {
    if req.inline_data.is_none() && req.data_path.is_none() {
        return TrainApiError::bad_request("provide either `inlineData` or `dataPath`")
            .into_response();
    }
    if let Some(ref raw) = req.inline_data
        && (raw.trim().is_empty() || raw.len() > MAX_INLINE_DATA_BYTES)
    {
        return TrainApiError::bad_request(format!(
            "`inlineData` must be non-empty and <= {MAX_INLINE_DATA_BYTES} bytes"
        ))
        .into_response();
    }

    let resolved_path = if let Some(ref dp) = req.data_path {
        match resolve_output_dir(
            dp.trim(),
            "dataPath",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => Some(p),
            Err(e) => return e.into_response(),
        }
    } else {
        None
    };

    let fmt = req
        .inline_format
        .as_deref()
        .unwrap_or("jsonl")
        .trim()
        .to_ascii_lowercase();
    let ext = match fmt.as_str() {
        "csv" => "csv",
        "tsv" => "tsv",
        _ => "jsonl",
    };
    let inline_data = req.inline_data;

    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let tmp_dir = std::env::temp_dir().join(format!("tensa_clean_{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
        let run = (|| -> Result<serde_json::Value, String> {
            let src_path = if let Some(p) = resolved_path {
                p
            } else {
                let p = tmp_dir.join(format!("input.{ext}"));
                std::fs::write(&p, inline_data.as_deref().unwrap_or(""))
                    .map_err(|e| e.to_string())?;
                p
            };
            let out_path = tmp_dir.join("cleaned.jsonl");
            let summary = clean_sft_dataset_to_jsonl(&src_path, &out_path, None)
                .map_err(|e| e.to_string())?;
            let cleaned_jsonl = std::fs::read_to_string(&out_path).map_err(|e| e.to_string())?;
            Ok(serde_json::json!({
                "inputRows": summary.input_rows,
                "keptRows": summary.kept_rows,
                "removedDuplicates": summary.removed_duplicates,
                "removedMalformed": summary.removed_malformed,
                "removedTruncated": summary.removed_truncated,
                "cleanedJsonl": cleaned_jsonl,
            }))
        })();
        let _ = std::fs::remove_dir_all(&tmp_dir);
        run
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => TrainApiError::bad_request(format!("clean failed: {e}")).into_response(),
        Err(e) => TrainApiError::internal(format!("clean worker panicked: {e}")).into_response(),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct SynthDatasetRequest {
    idea: String,
    count: Option<usize>,
    api_base: Option<String>,
    api_model: Option<String>,
    api_key: Option<String>,
    seed_examples: Option<String>,
}

fn parse_synth_jsonl_pairs(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let t = line.trim().trim_start_matches('-').trim();
        if t.starts_with('{')
            && t.ends_with('}')
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(t)
            && let (Some(p), Some(c)) = (
                v.get("prompt")
                    .or_else(|| v.get("question"))
                    .and_then(serde_json::Value::as_str),
                v.get("completion")
                    .or_else(|| v.get("answer"))
                    .or_else(|| v.get("output"))
                    .and_then(serde_json::Value::as_str),
            )
        {
            out.push((p.to_owned(), c.to_owned()));
        }
    }
    if !out.is_empty() {
        return out;
    }
    if let (Some(l), Some(r)) = (raw.find('['), raw.rfind(']'))
        && l < r
        && let Ok(serde_json::Value::Array(arr)) = serde_json::from_str(&raw[l..=r])
    {
        for v in arr {
            if let (Some(p), Some(c)) = (
                v.get("prompt")
                    .or_else(|| v.get("question"))
                    .and_then(serde_json::Value::as_str),
                v.get("completion")
                    .or_else(|| v.get("answer"))
                    .or_else(|| v.get("output"))
                    .and_then(serde_json::Value::as_str),
            ) {
                out.push((p.to_owned(), c.to_owned()));
            }
        }
    }
    out
}

/// `POST /v1/train/synth` — generates clean, deduplicated SFT JSONL pairs from a plain-language
/// idea via an OpenAI-compatible endpoint (uses explicit `apiBase`/`apiKey`, `OPENAI_API_KEY`, or
/// automatically routes to an available local chat model served by this `tensa serve` instance).
pub(super) async fn synth_train_dataset(
    State(state): State<TensaServerState>,
    headers: axum::http::HeaderMap,
    Json(req): Json<SynthDatasetRequest>,
) -> Response {
    let idea = req.idea.trim();
    if idea.is_empty() || idea.len() > 4096 {
        return TrainApiError::bad_request("`idea` must be 1..=4096 bytes").into_response();
    }
    let count = req.count.unwrap_or(20).clamp(1, 200);
    let api_key = req
        .api_key
        .filter(|k| !k.trim().is_empty())
        .or_else(|| {
            std::env::var("OPENAI_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty())
        })
        .unwrap_or_default();

    let local_origin = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .filter(|h| !h.trim().is_empty())
        .map_or_else(
            || "http://127.0.0.1:8420".to_owned(),
            |h| format!("http://{}", h.trim()),
        );

    let (url, api_model) = if let Some(custom_base) = req.api_base.filter(|s| !s.trim().is_empty())
    {
        let u = format!("{}/chat/completions", custom_base.trim_end_matches('/'));
        let m = req
            .api_model
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "gpt-4o-mini".to_owned());
        (u, m)
    } else if !api_key.is_empty() {
        let m = req
            .api_model
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "gpt-4o-mini".to_owned());
        ("https://api.openai.com/v1/chat/completions".to_owned(), m)
    } else if crate::causal_lm_service(&state).is_some() {
        (
            format!("{local_origin}/v1/lm/chat/completions"),
            req.api_model
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "default".to_owned()),
        )
    } else {
        let local_chat = state.models.list_models().into_iter().find(|m| {
            let cap = format!("{:?}", m.descriptor.capabilities).to_ascii_lowercase();
            cap.contains("chat")
                || cap.contains("llm")
                || m.descriptor.id.to_ascii_lowercase().contains("qwen")
        });
        if let Some(m_info) = local_chat {
            (
                format!("{local_origin}/v1/chat/completions"),
                req.api_model
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(m_info.descriptor.id),
            )
        } else {
            return TrainApiError::bad_request(
                "No local chat model is loaded and OPENAI_API_KEY is not set. Enter an API key \
                 (or OpenAI-compatible API Base URL) above, or launch `tensa serve --lm-model \
                 qwen3-1.7b` for offline dataset generation.",
            )
            .into_response();
        }
    };

    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(90))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return TrainApiError::internal(format!("HTTP client error: {e}")).into_response();
        }
    };

    let seed_ctx = req
        .seed_examples
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            format!(
                "\nStyle seed examples:\n{}\n",
                s.chars().take(2000).collect::<String>()
            )
        })
        .unwrap_or_default();

    let mut collected: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let batch_n = 10_usize;
    let max_rounds = (count.div_ceil(batch_n) * 2).clamp(2, 12);

    for round in 0..max_rounds {
        if collected.len() >= count {
            break;
        }
        let needed = (count - collected.len()).min(batch_n);
        let user_prompt = format!(
            "Task goal: {idea}\n{seed_ctx}Generate {needed} diverse, realistic training examples \
             (batch #{round}). Output ONLY valid JSONL lines (one JSON object per line with \
             string fields `prompt` and `completion`), with no extra commentary."
        );
        let mut http_req = client.post(&url).json(&serde_json::json!({
            "model": api_model,
            "temperature": 0.85,
            "messages": [
                {"role": "system", "content": "Output ONLY JSONL lines of {\"prompt\":\"...\",\"completion\":\"...\"}."},
                {"role": "user", "content": user_prompt}
            ]
        }));
        if !api_key.is_empty() {
            http_req = http_req.bearer_auth(&api_key);
        }
        let resp = match http_req.send().await {
            Ok(r) => r,
            Err(e) => {
                return TrainApiError::bad_request(format!(
                    "failed contacting synthesis API `{url}` (start a local chat model or supply \
                     an OpenAI-compatible API Base + Key): {e}"
                ))
                .into_response();
            }
        };
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return TrainApiError::bad_request(format!(
                "synthesis API returned HTTP {st}: {}",
                truncate_str_chars(&txt, 240)
            ))
            .into_response();
        }
        let body: serde_json::Value = match resp.json().await {
            Ok(v) => v,
            Err(e) => {
                return TrainApiError::bad_request(format!("invalid synthesis JSON: {e}"))
                    .into_response();
            }
        };
        let content = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        for (p, c) in parse_synth_jsonl_pairs(content) {
            let key = p.trim().to_ascii_lowercase();
            if !key.is_empty() && !c.trim().is_empty() && seen.insert(key) {
                collected.push((p, c));
                if collected.len() >= count {
                    break;
                }
            }
        }
    }

    if collected.is_empty() {
        return TrainApiError::bad_request(
            "synthesis model returned 0 valid JSONL examples; try clarifying your idea or using a \
             stronger API model",
        )
        .into_response();
    }

    let mut jsonl = String::new();
    for (p, c) in &collected {
        if let Ok(line) = serde_json::to_string(&serde_json::json!({
            "prompt": p,
            "completion": c,
        })) {
            jsonl.push_str(&line);
            jsonl.push('\n');
        }
    }

    Json(serde_json::json!({
        "count": collected.len(),
        "jsonl": jsonl,
    }))
    .into_response()
}
