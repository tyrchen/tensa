//! Resumable line-buffered JSONL I/O, truncated-tail recovery, exact `id` deduplication, and
//! CTTP v1 `@@colt-metric` progress formatting for offline batch inference (`clade:RFC-172`,
//! `clade:DES-581`).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::HashSet,
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    data::ChatMessage,
    error::{LmTrainError, Result},
};

/// One parsed input record loaded from an offline batch-inference JSONL file.
#[derive(Debug, Clone)]
pub struct BatchJsonlInputRecord {
    /// Stable unique record identifier (from `--id-field`, or `"line-<N>"` fallback).
    pub id: String,
    /// Raw prompt string (present when `--prompt-field` is used).
    pub prompt: Option<String>,
    /// Chat messages (present when `--messages-field` is used).
    pub messages: Option<Vec<ChatMessage>>,
}

/// Recovery summary returned by [`prepare_resumable_jsonl_output`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResumeRecoveryReport {
    /// Completed record IDs already present in the output file.
    pub completed_ids: HashSet<String>,
    /// Number of valid completed lines retained.
    pub valid_lines: usize,
    /// Number of corrupted/truncated trailing bytes stripped from the output file.
    pub truncated_tail_bytes: u64,
}

/// One output record written atomically as a single JSONL line.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchJsonlOutputRecord {
    /// Record ID matching the input JSONL.
    pub id: String,
    /// Generated text output.
    pub output: String,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Completion token count.
    pub completion_tokens: usize,
    /// Stop reason (`"stop"`, `"length"`, or `"cancelled"`).
    pub finish_reason: String,
}

/// Loads input records from a JSONL file, extracting either `prompt_field` or `messages_field`
/// and deduplicating against `skip_ids`.
///
/// # Errors
///
/// Returns [`LmTrainError`] on I/O errors, malformed JSON lines, or missing required fields.
pub fn load_batch_jsonl_inputs(
    input_path: &Path,
    prompt_field: &str,
    messages_field: Option<&str>,
    id_field: &str,
    skip_ids: &HashSet<String>,
) -> Result<(Vec<BatchJsonlInputRecord>, usize)> {
    let file = File::open(input_path)?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();
    let mut total_rows = 0_usize;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        total_rows += 1;
        let val: Value = serde_json::from_str(trimmed).map_err(|e| {
            LmTrainError::Config(format!("invalid JSON on input line {}: {e}", line_idx + 1))
        })?;
        let obj = val.as_object().ok_or_else(|| {
            LmTrainError::Config(format!("input line {} must be a JSON object", line_idx + 1))
        })?;
        let id = extract_id_string(obj.get(id_field))
            .unwrap_or_else(|| format!("line-{}", line_idx + 1));
        if skip_ids.contains(&id) {
            continue;
        }

        if let Some(mf) = messages_field {
            let msg_val = obj.get(mf).ok_or_else(|| {
                LmTrainError::Config(format!(
                    "input line {} missing messages field `{mf}`",
                    line_idx + 1
                ))
            })?;
            let messages: Vec<ChatMessage> =
                serde_json::from_value(msg_val.clone()).map_err(|e| {
                    LmTrainError::Config(format!(
                        "input line {} invalid messages field `{mf}`: {e}",
                        line_idx + 1
                    ))
                })?;
            records.push(BatchJsonlInputRecord {
                id,
                prompt: None,
                messages: Some(messages),
            });
        } else {
            let prompt = obj
                .get(prompt_field)
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    LmTrainError::Config(format!(
                        "input line {} missing string prompt field `{prompt_field}`",
                        line_idx + 1
                    ))
                })?
                .to_owned();
            records.push(BatchJsonlInputRecord {
                id,
                prompt: Some(prompt),
                messages: None,
            });
        }
    }

    Ok((records, total_rows))
}

fn extract_id_string(val: Option<&Value>) -> Option<String> {
    match val? {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Scans an existing JSONL output file for `--resume`, truncating any incomplete or corrupted
/// trailing line left by a crash/preemption and returning the exact set of completed `id`s.
///
/// If `output_path` does not exist yet, returns an empty [`ResumeRecoveryReport`].
///
/// # Errors
///
/// Propagates file I/O errors.
pub fn prepare_resumable_jsonl_output(
    output_path: &Path,
    id_field: &str,
) -> Result<ResumeRecoveryReport> {
    if !output_path.exists() {
        return Ok(ResumeRecoveryReport::default());
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(output_path)?;
    let orig_len = file.metadata()?.len();
    let mut raw = Vec::with_capacity(usize::try_from(orig_len).unwrap_or(0));
    file.read_to_end(&mut raw)?;

    let mut report = ResumeRecoveryReport::default();
    let mut last_valid_end: u64 = 0;
    let mut pos: usize = 0;

    while pos < raw.len() {
        let Some(nl_rel) = raw[pos..].iter().position(|&b| b == b'\n') else {
            // Unterminated trailing line (preempted mid-write): truncate from `pos`.
            break;
        };
        let line_end = pos + nl_rel + 1;
        let line_slice = &raw[pos..pos + nl_rel];
        let trimmed = match std::str::from_utf8(line_slice) {
            Ok(s) => s.trim(),
            Err(_) => break,
        };
        if trimmed.is_empty() {
            pos = line_end;
            last_valid_end = pos as u64;
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            // Corrupted partial JSON line at tail: truncate from `pos`.
            break;
        };
        if let Some(id) = val
            .as_object()
            .and_then(|o| extract_id_string(o.get(id_field)))
        {
            report.completed_ids.insert(id);
            report.valid_lines += 1;
            pos = line_end;
            last_valid_end = pos as u64;
        } else {
            break;
        }
    }

    if last_valid_end < orig_len {
        file.set_len(last_valid_end)?;
        file.seek(SeekFrom::End(0))?;
        file.sync_data()?;
        report.truncated_tail_bytes = orig_len - last_valid_end;
    }

    Ok(report)
}

/// Line-buffered atomic JSONL writer with periodic `sync_data()` checkpointing.
#[derive(Debug)]
pub struct ResumableJsonlWriter {
    writer: BufWriter<File>,
    id_field: String,
    output_field: String,
    written_since_sync: usize,
    checkpoint_every: usize,
}

impl ResumableJsonlWriter {
    /// Opens `output_path` for creation (`append == false`) or appending after resume recovery
    /// (`append == true`).
    ///
    /// # Errors
    ///
    /// Propagates file creation/open errors.
    pub fn open(
        output_path: &Path,
        id_field: impl Into<String>,
        output_field: impl Into<String>,
        append: bool,
        checkpoint_every: usize,
    ) -> Result<Self> {
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = if append {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(output_path)?
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(output_path)?
        };
        Ok(Self {
            writer: BufWriter::with_capacity(256 * 1024, file),
            id_field: id_field.into(),
            output_field: output_field.into(),
            written_since_sync: 0,
            checkpoint_every: checkpoint_every.max(1),
        })
    }

    /// Serializes and writes one complete JSONL record atomically with trailing `\n`.
    ///
    /// Returns `true` when this write triggered a periodic `flush + sync_data` checkpoint.
    ///
    /// # Errors
    ///
    /// Propagates serialization or I/O errors.
    pub fn write_record(&mut self, rec: &BatchJsonlOutputRecord) -> Result<bool> {
        let mut map = Map::new();
        map.insert(self.id_field.clone(), Value::String(rec.id.clone()));
        map.insert(self.output_field.clone(), Value::String(rec.output.clone()));
        map.insert(
            "prompt_tokens".to_owned(),
            Value::Number(rec.prompt_tokens.into()),
        );
        map.insert(
            "completion_tokens".to_owned(),
            Value::Number(rec.completion_tokens.into()),
        );
        map.insert(
            "finish_reason".to_owned(),
            Value::String(rec.finish_reason.clone()),
        );
        let line = Value::Object(map).to_string();
        self.writer.write_all(line.as_bytes())?;
        self.writer.write_all(b"\n")?;
        self.written_since_sync += 1;

        if self.written_since_sync >= self.checkpoint_every {
            self.sync_checkpoint()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Flushes buffered lines and calls `sync_data()` to commit to durable storage.
    ///
    /// # Errors
    ///
    /// Propagates flush or fsync errors.
    pub fn sync_checkpoint(&mut self) -> Result<()> {
        self.writer.flush()?;
        self.writer.get_ref().sync_data()?;
        self.written_since_sync = 0;
        Ok(())
    }
}

/// Telemetry payload formatted as a single CTTP v1 `@@colt-metric <json>` stdout line.
#[derive(Debug, Clone, Copy)]
pub struct BatchInferColtMetric<'a> {
    /// Current pipeline phase (`"load"`, `"infer"`, `"checkpoint"`, `"done"`).
    pub phase: &'a str,
    /// Completed requests so far (including resumed items).
    pub completed: usize,
    /// Total requests in the input dataset.
    pub total: usize,
    /// Throughput in generated output tokens per second.
    pub tok_per_sec: f64,
    /// Throughput in completed requests per second.
    pub req_per_sec: f64,
    /// Estimated remaining wall-clock seconds (`None` when unknown).
    pub eta_s: Option<f64>,
    /// Radix prefix-cache hit rate in `[0.0, 1.0]`.
    pub prefix_hit_rate: f64,
    /// Currently active KV blocks.
    pub active_blocks: usize,
    /// Currently free KV blocks.
    pub free_blocks: usize,
}

/// Formats a CTTP v1 `@@colt-metric` JSON line for batch inference reporting (`clade:DES-581`).
#[must_use]
pub fn format_batch_infer_colt_metric(m: &BatchInferColtMetric<'_>) -> String {
    let mut obj = Map::new();
    obj.insert("phase".to_owned(), Value::String(m.phase.to_owned()));
    obj.insert("step".to_owned(), Value::Number(m.completed.into()));
    obj.insert("total_steps".to_owned(), Value::Number(m.total.into()));
    if m.tok_per_sec.is_finite() {
        obj.insert(
            "tok_per_sec".to_owned(),
            serde_json::json!((m.tok_per_sec * 10.0).round() / 10.0),
        );
    }
    if m.req_per_sec.is_finite() {
        obj.insert(
            "req_per_sec".to_owned(),
            serde_json::json!((m.req_per_sec * 100.0).round() / 100.0),
        );
    }
    if let Some(eta) = m.eta_s
        && eta.is_finite()
        && eta >= 0.0
    {
        obj.insert("eta_s".to_owned(), serde_json::json!(eta.round()));
    }
    if m.prefix_hit_rate.is_finite() {
        obj.insert(
            "prefix_hit_rate".to_owned(),
            serde_json::json!((m.prefix_hit_rate * 1000.0).round() / 1000.0),
        );
    }
    obj.insert(
        "active_blocks".to_owned(),
        Value::Number(m.active_blocks.into()),
    );
    obj.insert(
        "free_blocks".to_owned(),
        Value::Number(m.free_blocks.into()),
    );
    format!("@@colt-metric {}", Value::Object(obj))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn test_should_truncate_corrupted_jsonl_tail_and_dedup_completed_ids_on_resume() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out_path = dir.path().join("out.jsonl");

        let mut writer =
            ResumableJsonlWriter::open(&out_path, "id", "output", false, 2).expect("open");
        writer
            .write_record(&BatchJsonlOutputRecord {
                id: "r1".to_owned(),
                output: "hello".to_owned(),
                prompt_tokens: 10,
                completion_tokens: 3,
                finish_reason: "stop".to_owned(),
            })
            .expect("w1");
        writer
            .write_record(&BatchJsonlOutputRecord {
                id: "r2".to_owned(),
                output: "world".to_owned(),
                prompt_tokens: 12,
                completion_tokens: 4,
                finish_reason: "length".to_owned(),
            })
            .expect("w2");
        writer.sync_checkpoint().expect("sync");
        drop(writer);

        // Simulate a spot preemption cutting off the 3rd JSONL record mid-write!
        {
            let mut f = OpenOptions::new()
                .append(true)
                .open(&out_path)
                .expect("app");
            f.write_all(br#"{"id":"r3","output":"partial_trunc"#)
                .expect("corrupt tail");
            f.sync_data().expect("sync");
        }

        let recovery = prepare_resumable_jsonl_output(&out_path, "id").expect("recover");
        assert_eq!(recovery.valid_lines, 2);
        assert!(recovery.truncated_tail_bytes > 0);
        assert!(recovery.completed_ids.contains("r1"));
        assert!(recovery.completed_ids.contains("r2"));
        assert!(!recovery.completed_ids.contains("r3"));

        // Verify input loader skips r1 and r2 and retains r3.
        let in_path = dir.path().join("in.jsonl");
        std::fs::write(
            &in_path,
            "{\"id\":\"r1\",\"prompt\":\"p1\"}\n{\"id\":\"r2\",\"prompt\":\"p2\"}\n{\"id\":\"r3\",\
             \"prompt\":\"p3\"}\n",
        )
        .expect("write in");
        let (pending, total) =
            load_batch_jsonl_inputs(&in_path, "prompt", None, "id", &recovery.completed_ids)
                .expect("load");
        assert_eq!(total, 3);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "r3");

        // Append r3 and confirm file parses cleanly with zero duplicates.
        let mut writer2 =
            ResumableJsonlWriter::open(&out_path, "id", "output", true, 2).expect("open append");
        writer2
            .write_record(&BatchJsonlOutputRecord {
                id: "r3".to_owned(),
                output: "clean".to_owned(),
                prompt_tokens: 8,
                completion_tokens: 2,
                finish_reason: "stop".to_owned(),
            })
            .expect("w3");
        writer2.sync_checkpoint().expect("sync2");
        drop(writer2);

        let final_recovery = prepare_resumable_jsonl_output(&out_path, "id").expect("final");
        assert_eq!(final_recovery.valid_lines, 3);
        assert_eq!(final_recovery.truncated_tail_bytes, 0);
        assert_eq!(final_recovery.completed_ids.len(), 3);
    }

    #[test]
    fn test_should_format_cttp_v1_colt_metric_json_line() {
        let line = format_batch_infer_colt_metric(&BatchInferColtMetric {
            phase: "infer",
            completed: 500,
            total: 1000,
            tok_per_sec: 12345.67,
            req_per_sec: 185.43,
            eta_s: Some(2.7),
            prefix_hit_rate: 0.9125,
            active_blocks: 64,
            free_blocks: 128,
        });
        assert!(line.starts_with("@@colt-metric "));
        let val: Value = serde_json::from_str(&line["@@colt-metric ".len()..]).expect("json");
        assert_eq!(val["phase"], "infer");
        assert_eq!(val["step"], 500);
        assert_eq!(val["total_steps"], 1000);
        assert_eq!(val["active_blocks"], 64);
        assert_eq!(val["free_blocks"], 128);
    }
}
