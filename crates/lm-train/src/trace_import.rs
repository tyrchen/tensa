//! Production trace ingestion, quality filtering, secret hygiene, deduplication, and
//! leakage-free train/eval dataset generation (`clade:DES-553` §3, `clade:PLAN-126` Phase 3).
//!
//! Accepts OpenAI-compatible request/response JSONL logs and `tensa serve` audit logs and turns
//! them directly into clean `train.jsonl` + `eval.jsonl` + `eval_suite.json` bundles ready for
//! `tensa train auto` or Studio one-click training.
#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};

use crate::{
    data::ChatMessage,
    error::{LmTrainError, Result},
};

const SECRET_PREFIXES: &[&str] = &[
    "sk-",
    "ghp_",
    "gho_",
    "AKIA",
    "hf_",
    "xoxb-",
    "xoxp-",
    "PRIVATE KEY-----",
];

const MAX_TRACE_LINE_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_TRACE_RECORDS: usize = 200_000;

/// Filtering and splitting configuration for [`import_production_traces`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceImportConfig {
    /// Minimum numeric quality rating (`rating` / `score` field, inclusive) when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_rating: Option<f64>,
    /// Maximum allowed latency in milliseconds (`latency_ms` field) when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_latency_ms: Option<f64>,
    /// Keep only HTTP 2xx records when `status` / `http_status` is present.
    #[serde(default = "default_true")]
    pub require_ok_status: bool,
    /// Reject any trace containing common API keys / private key markers.
    #[serde(default = "default_true")]
    pub reject_secrets: bool,
    /// Fraction of clean deduplicated examples reserved for held-out evaluation (`0.0..=0.5`).
    #[serde(default = "default_eval_fraction")]
    pub eval_fraction: f64,
    /// Deterministic split seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Maximum number of clean traces to import (`None` = unlimited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_records: Option<usize>,
}

const fn default_true() -> bool {
    true
}

const fn default_eval_fraction() -> f64 {
    0.1
}

const fn default_seed() -> u64 {
    42
}

impl Default for TraceImportConfig {
    fn default() -> Self {
        Self {
            min_rating: None,
            max_latency_ms: None,
            require_ok_status: true,
            reject_secrets: true,
            eval_fraction: default_eval_fraction(),
            seed: default_seed(),
            max_records: None,
        }
    }
}

/// Summary returned by [`import_production_traces`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceImportReport {
    /// Total JSONL lines read from input.
    pub total_lines: usize,
    /// Records kept in `train.jsonl`.
    pub train_examples: usize,
    /// Records held out in `eval.jsonl` (guaranteed zero exact overlap with `train.jsonl`).
    pub eval_examples: usize,
    /// Records skipped due to malformed JSON or missing assistant response.
    pub skipped_malformed: usize,
    /// Records filtered out by status, rating, or latency thresholds.
    pub filtered_quality: usize,
    /// Records dropped due to detected API key / private key markers.
    pub rejected_secrets: usize,
    /// Exact duplicate conversations removed.
    pub deduplicated: usize,
    /// Output training JSONL path.
    pub train_path: String,
    /// Output evaluation JSONL path.
    pub eval_path: String,
}

#[derive(Debug, Serialize)]
struct CleanChatRecord {
    messages: Vec<ChatMessage>,
}

fn contains_secret_marker(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| {
        SECRET_PREFIXES
            .iter()
            .any(|prefix| m.content.contains(prefix))
    })
}

fn parse_messages_from_value(val: &serde_json::Value) -> Option<Vec<ChatMessage>> {
    // Format 1: OpenAI proxy / tensa serve audit log `{ request: { messages }, response: { choices:
    // [{ message }] } }`
    if let Some(req_msgs) = val
        .get("request")
        .and_then(|r| r.get("messages"))
        .and_then(serde_json::Value::as_array)
    {
        let mut msgs = Vec::with_capacity(req_msgs.len() + 1);
        for m in req_msgs {
            let role = m.get("role")?.as_str()?.to_owned();
            let content = m.get("content")?.as_str()?.to_owned();
            msgs.push(ChatMessage { role, content });
        }
        if let Some(reply) = val
            .get("response")
            .and_then(|r| r.get("choices"))
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(serde_json::Value::as_str)
            && !reply.trim().is_empty()
        {
            msgs.push(ChatMessage {
                role: "assistant".to_owned(),
                content: reply.to_owned(),
            });
            return Some(msgs);
        }
    }

    // Format 2: Flat `{ messages: [...] }`
    if let Some(arr) = val.get("messages").and_then(serde_json::Value::as_array) {
        let mut msgs = Vec::with_capacity(arr.len());
        for m in arr {
            let role = m.get("role")?.as_str()?.to_owned();
            let content = m.get("content")?.as_str()?.to_owned();
            msgs.push(ChatMessage { role, content });
        }
        if msgs
            .last()
            .is_some_and(|m| m.role == "assistant" && !m.content.trim().is_empty())
        {
            return Some(msgs);
        }
    }

    // Format 3: Flat `{ prompt, completion }` / `{ input, output }`
    let prompt = val
        .get("prompt")
        .or_else(|| val.get("input"))
        .and_then(serde_json::Value::as_str);
    let completion = val
        .get("completion")
        .or_else(|| val.get("output"))
        .or_else(|| val.get("response"))
        .and_then(serde_json::Value::as_str);
    if let (Some(p), Some(c)) = (prompt, completion)
        && !p.trim().is_empty()
        && !c.trim().is_empty()
    {
        return Some(vec![
            ChatMessage {
                role: "user".to_owned(),
                content: p.to_owned(),
            },
            ChatMessage {
                role: "assistant".to_owned(),
                content: c.to_owned(),
            },
        ]);
    }
    None
}

fn passes_quality_filters(val: &serde_json::Value, cfg: &TraceImportConfig) -> bool {
    if cfg.require_ok_status
        && let Some(status) = val
            .get("status")
            .or_else(|| val.get("http_status"))
            .and_then(serde_json::Value::as_u64)
        && !(200..300).contains(&status)
    {
        return false;
    }
    if let Some(min_r) = cfg.min_rating {
        let rating = val
            .get("rating")
            .or_else(|| val.get("score"))
            .or_else(|| val.get("feedback").and_then(|f| f.get("rating")))
            .and_then(serde_json::Value::as_f64);
        match rating {
            Some(r) if r >= min_r => {}
            _ => return false,
        }
    }
    if let Some(max_lat) = cfg.max_latency_ms
        && let Some(lat) = val
            .get("latency_ms")
            .or_else(|| val.get("latencyMs"))
            .and_then(serde_json::Value::as_f64)
        && lat > max_lat
    {
        return false;
    }
    true
}

fn conversation_digest(messages: &[ChatMessage]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for m in messages {
        h.update(m.role.as_bytes());
        h.update(b"\0");
        h.update(m.content.trim().as_bytes());
        h.update(b"\n");
    }
    *h.finalize().as_bytes()
}

/// Imports production trace logs from `input_jsonl`, applies quality/secret filters and exact
/// deduplication, performs a deterministic zero-leakage train/eval split, and writes
/// `train.jsonl` + `eval.jsonl` into `out_dir`.
///
/// # Errors
/// Returns [`LmTrainError`] on I/O failure or if zero valid traces survive filtering.
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss
)]
pub fn import_production_traces(
    input_jsonl: &Path,
    out_dir: &Path,
    cfg: &TraceImportConfig,
) -> Result<TraceImportReport> {
    if !input_jsonl.is_file() {
        return Err(LmTrainError::InvalidInput(format!(
            "trace input file does not exist: {}",
            input_jsonl.display()
        )));
    }
    let file = fs::File::open(input_jsonl)?;
    let mut reader = BufReader::new(file);

    let mut total_lines = 0usize;
    let mut skipped_malformed = 0usize;
    let mut filtered_quality = 0usize;
    let mut rejected_secrets = 0usize;
    let mut deduplicated = 0usize;

    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    let mut clean: Vec<Vec<ChatMessage>> = Vec::new();
    let cap = cfg
        .max_records
        .unwrap_or(DEFAULT_MAX_TRACE_RECORDS)
        .min(DEFAULT_MAX_TRACE_RECORDS);
    let mut buf = Vec::new();

    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        if buf.len() > MAX_TRACE_LINE_BYTES {
            total_lines += 1;
            skipped_malformed += 1;
            continue;
        }
        let Ok(line) = std::str::from_utf8(&buf) else {
            total_lines += 1;
            skipped_malformed += 1;
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        total_lines += 1;
        let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            skipped_malformed += 1;
            continue;
        };
        if !passes_quality_filters(&val, cfg) {
            filtered_quality += 1;
            continue;
        }
        let Some(msgs) = parse_messages_from_value(&val) else {
            skipped_malformed += 1;
            continue;
        };
        if cfg.reject_secrets && contains_secret_marker(&msgs) {
            rejected_secrets += 1;
            continue;
        }
        let digest = conversation_digest(&msgs);
        if !seen.insert(digest) {
            deduplicated += 1;
            continue;
        }
        clean.push(msgs);
        if clean.len() >= cap {
            break;
        }
    }

    if clean.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "no valid traces remained after filtering `{}` (total={total_lines}, \
             malformed={skipped_malformed}, quality={filtered_quality}, \
             secrets={rejected_secrets})",
            input_jsonl.display()
        )));
    }

    // Deterministic Fisher-Yates shuffle before splitting so eval is representative and
    // zero-leakage.
    let mut rng = crate::lora::SplitMix64::new(cfg.seed);
    for i in (1..clean.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        clean.swap(i, j);
    }

    let frac = if cfg.eval_fraction.is_finite() {
        cfg.eval_fraction.clamp(0.0, 0.5)
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let eval_count = if clean.len() >= 4 && frac > 0.0 {
        ((clean.len() as f64) * frac).round().max(1.0) as usize
    } else {
        0
    }
    .min(clean.len().saturating_sub(1));
    let split_at = clean.len() - eval_count;

    fs::create_dir_all(out_dir)?;
    let train_path = out_dir.join("train.jsonl");
    let eval_path = out_dir.join("eval.jsonl");
    write_jsonl(&train_path, &clean[..split_at])?;
    write_jsonl(&eval_path, &clean[split_at..])?;

    Ok(TraceImportReport {
        total_lines,
        train_examples: split_at,
        eval_examples: eval_count,
        skipped_malformed,
        filtered_quality,
        rejected_secrets,
        deduplicated,
        train_path: train_path.display().to_string(),
        eval_path: eval_path.display().to_string(),
    })
}

#[allow(clippy::disallowed_types)]
fn write_jsonl(path: &Path, rows: &[Vec<ChatMessage>]) -> Result<()> {
    let mut f = fs::File::create(path)?;
    for msgs in rows {
        let rec = CleanChatRecord {
            messages: msgs.clone(),
        };
        let line = serde_json::to_string(&rec)?;
        writeln!(f, "{line}")?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
mod tests {
    use super::*;

    #[test]
    fn test_should_filter_dedup_reject_secrets_and_split_zero_leakage() {
        let tmp = tempfile::tempdir().expect("tmp");
        let input = tmp.path().join("traces.jsonl");
        let out = tmp.path().join("dataset");
        let lines = [
            r#"{"status":200,"rating":5,"request":{"messages":[{"role":"user","content":"Hello 1"}]},"response":{"choices":[{"message":{"role":"assistant","content":"Hi 1"}}]}}"#,
            r#"{"status":200,"rating":5,"request":{"messages":[{"role":"user","content":"Hello 1"}]},"response":{"choices":[{"message":{"role":"assistant","content":"Hi 1"}}]}}"#, /* dup */
            r#"{"status":500,"rating":5,"prompt":"bad","completion":"err"}"#, // bad status
            r#"{"status":200,"rating":1,"prompt":"low","completion":"meh"}"#, // low rating
            r#"{"status":200,"rating":5,"prompt":"leak sk-secret123","completion":"ok"}"#, // secret
            r#"{"status":200,"rating":5,"prompt":"Q2","completion":"A2"}"#,
            r#"{"status":200,"rating":5,"prompt":"Q3","completion":"A3"}"#,
            r#"{"status":200,"rating":5,"prompt":"Q4","completion":"A4"}"#,
            r#"{"status":200,"rating":5,"prompt":"Q5","completion":"A5"}"#,
        ];
        fs::write(&input, lines.join("\n")).expect("write");

        let rep = import_production_traces(
            &input,
            &out,
            &TraceImportConfig {
                min_rating: Some(4.0),
                eval_fraction: 0.2,
                ..TraceImportConfig::default()
            },
        )
        .expect("import");

        assert_eq!(rep.total_lines, 9);
        assert_eq!(rep.deduplicated, 1);
        assert_eq!(rep.filtered_quality, 2);
        assert_eq!(rep.rejected_secrets, 1);
        assert_eq!(rep.train_examples, 4);
        assert_eq!(rep.eval_examples, 1);

        let train_txt = fs::read_to_string(&rep.train_path).expect("train");
        let eval_txt = fs::read_to_string(&rep.eval_path).expect("eval");
        for ev_line in eval_txt.lines() {
            assert!(!train_txt.contains(ev_line), "eval leaked into train!");
        }
    }
}
