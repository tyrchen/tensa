use std::path::{Path, PathBuf};

use parquet::file::reader::{FileReader, SerializedFileReader};

use super::{
    parquet_io::{
        collect_parquet_shards, count_parquet_rows, parquet_row_to_json, parse_delimited_table,
        read_bounded_jsonl,
    },
    sft::extract_raw_sft_json_rows,
    types::{DatasetSamplePreview, DetectedDatasetKind},
};
use crate::{
    error::{LmTrainError, Result},
    tok_cache::{TokenizedDataset, is_tok_safetensors_path},
};

fn classify_json_object(obj: &serde_json::Map<String, serde_json::Value>) -> DetectedDatasetKind {
    if obj.contains_key("chosen") && obj.contains_key("rejected") {
        return DetectedDatasetKind::Dpo;
    }
    if obj.contains_key("audio") && obj.contains_key("text") {
        return DetectedDatasetKind::Asr;
    }
    if obj.contains_key("candidates") && obj.contains_key("gold_idx") {
        return DetectedDatasetKind::Reranker;
    }
    if obj.contains_key("messages")
        || obj.contains_key("conversations")
        || obj.contains_key("instruction")
        || obj.contains_key("completion")
        || obj.contains_key("response")
        || obj.contains_key("output")
        || obj.contains_key("assistant")
    {
        return DetectedDatasetKind::Sft;
    }
    if obj.contains_key("prompt") && obj.contains_key("answer") {
        return DetectedDatasetKind::Grpo;
    }
    if obj.contains_key("text") {
        return DetectedDatasetKind::TextCorpus;
    }
    DetectedDatasetKind::Sft
}

/// Inspects a file or directory (`.tok.safetensors`, `.parquet`, `.jsonl`, `.csv`, `.tsv`, `.md`,
/// `.txt`, or sharded directory) to automatically identify its training dataset kind (`Sft`,
/// `Dpo`, `Grpo`, `Asr`, or `TextCorpus`).
///
/// # Errors
///
/// Returns [`LmTrainError`] if the path does not exist or cannot be read.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn detect_dataset_kind(path: &Path) -> Result<DetectedDatasetKind> {
    if is_tok_safetensors_path(path) {
        return Ok(DetectedDatasetKind::Sft);
    }
    let pq_shards = collect_parquet_shards(path)?;
    if let Some(first_shard) = pq_shards.first() {
        let file = std::fs::File::open(first_shard)?;
        let reader = SerializedFileReader::new(file).map_err(|e| {
            LmTrainError::InvalidInput(format!(
                "parquet `{}` open error: {e}",
                first_shard.display()
            ))
        })?;
        let mut iter = reader.get_row_iter(None).map_err(|e| {
            LmTrainError::InvalidInput(format!(
                "parquet `{}` row iter error: {e}",
                first_shard.display()
            ))
        })?;
        if let Some(row_res) = iter.next() {
            let row = row_res.map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "parquet `{}` first row error: {e}",
                    first_shard.display()
                ))
            })?;
            let val = parquet_row_to_json(&row);
            if let Some(obj) = val.as_object() {
                return Ok(classify_json_object(obj));
            }
        }
        return Ok(DetectedDatasetKind::Sft);
    }

    let meta = std::fs::metadata(path)?;
    if meta.is_dir() {
        let mut data_shards: Vec<PathBuf> = std::fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        matches!(
                            e.to_ascii_lowercase().as_str(),
                            "jsonl" | "json" | "csv" | "tsv"
                        )
                    })
            })
            .collect();
        data_shards.sort();
        if let Some(first) = data_shards.first() {
            return detect_dataset_kind(first);
        }
        return Ok(DetectedDatasetKind::TextCorpus);
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if matches!(ext.as_str(), "md" | "txt") {
        return Ok(DetectedDatasetKind::TextCorpus);
    }
    let text = read_bounded_jsonl(path)?;
    if matches!(ext.as_str(), "csv" | "tsv") {
        let delim = if ext == "tsv" { '\t' } else { ',' };
        let rows = parse_delimited_table(&text, delim);
        if let Some(header) = rows.first() {
            let cols: Vec<String> = header
                .iter()
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
            if cols.iter().any(|c| c == "chosen") && cols.iter().any(|c| c == "rejected") {
                return Ok(DetectedDatasetKind::Dpo);
            }
            if cols.iter().any(|c| c == "audio") && cols.iter().any(|c| c == "text") {
                return Ok(DetectedDatasetKind::Asr);
            }
            if cols.len() == 1 && cols[0] == "text" {
                return Ok(DetectedDatasetKind::TextCorpus);
            }
            return Ok(DetectedDatasetKind::Sft);
        }
    }
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)?;
        if let Some(obj) = val.as_object() {
            return Ok(classify_json_object(obj));
        }
        break;
    }
    Ok(DetectedDatasetKind::Sft)
}

fn extract_preview_pair_from_json(val: &serde_json::Value) -> Option<(String, String)> {
    let obj = val.as_object()?;
    if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
        let user = msgs
            .iter()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .unwrap_or("");
        let asst = msgs
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .unwrap_or("");
        if !user.is_empty() || !asst.is_empty() {
            return Some((user.to_owned(), asst.to_owned()));
        }
    }
    if let Some(convs) = obj.get("conversations").and_then(|v| v.as_array()) {
        let user = convs
            .iter()
            .find(|m| {
                matches!(
                    m.get("from").and_then(|r| r.as_str()),
                    Some("human" | "user")
                )
            })
            .and_then(|m| m.get("value").and_then(|c| c.as_str()))
            .unwrap_or("");
        let asst = convs
            .iter()
            .rev()
            .find(|m| {
                matches!(
                    m.get("from").and_then(|r| r.as_str()),
                    Some("gpt" | "assistant" | "model")
                )
            })
            .and_then(|m| m.get("value").and_then(|c| c.as_str()))
            .unwrap_or("");
        if !user.is_empty() || !asst.is_empty() {
            return Some((user.to_owned(), asst.to_owned()));
        }
    }
    if let (Some(p), Some(c)) = (
        obj.get("prompt")
            .or_else(|| obj.get("instruction"))
            .or_else(|| obj.get("question"))
            .or_else(|| obj.get("user"))
            .and_then(|v| v.as_str()),
        obj.get("completion")
            .or_else(|| obj.get("output"))
            .or_else(|| obj.get("answer"))
            .or_else(|| obj.get("chosen"))
            .or_else(|| obj.get("response"))
            .or_else(|| obj.get("assistant"))
            .and_then(|v| v.as_str()),
    ) {
        let full_prompt = match obj
            .get("input")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            Some(inp) => format!("{p}\n{inp}"),
            None => p.to_owned(),
        };
        return Some((full_prompt, c.to_owned()));
    }
    if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
        return Some(("(plain text)".to_owned(), t.to_owned()));
    }
    None
}

/// Fast zero-GPU preview over `.parquet` (file or shard dir), `.jsonl`, `.csv`, `.tsv`, or
/// `.tok.safetensors`.
///
/// Streams at most 2,000 rows for duplicate estimation and extracts up to `max_samples`
/// `(prompt, completion)` preview snippets so large Parquet corpora preview in milliseconds.
///
/// # Errors
///
/// Returns [`LmTrainError`] if the dataset cannot be opened.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn preview_dataset_samples(path: &Path, max_samples: usize) -> Result<DatasetSamplePreview> {
    const SCAN_CAP: usize = 2000;
    let cap_samples = max_samples.clamp(1, 20);

    if is_tok_safetensors_path(path) {
        let ds = TokenizedDataset::open_mmap(path)?;
        let meta = ds.meta();
        return Ok(DatasetSamplePreview {
            total_rows: meta.num_examples,
            duplicate_count: 0,
            samples: vec![(
                "(pre-tokenized mmap archive)".to_owned(),
                format!(
                    "{} examples · {} total tokens (p50={} p95={} max={})",
                    meta.num_examples, meta.total_tokens, meta.p50_len, meta.p95_len, meta.max_len
                ),
            )],
        });
    }

    let pq_shards = collect_parquet_shards(path)?;
    if !pq_shards.is_empty() {
        let total_rows = count_parquet_rows(path)?.unwrap_or(0);
        let mut seen = std::collections::HashSet::new();
        let mut duplicates = 0_usize;
        let mut samples = Vec::new();
        let mut scanned = 0_usize;

        'shards: for shard in pq_shards {
            let file = std::fs::File::open(&shard)?;
            let reader = SerializedFileReader::new(file).map_err(|e| {
                LmTrainError::InvalidInput(format!("parquet `{}` open error: {e}", shard.display()))
            })?;
            let iter = reader.get_row_iter(None).map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "parquet `{}` row iter error: {e}",
                    shard.display()
                ))
            })?;
            for row_res in iter {
                if scanned >= SCAN_CAP {
                    break 'shards;
                }
                let Ok(row) = row_res else {
                    continue;
                };
                let val = parquet_row_to_json(&row);
                scanned += 1;
                if let Some((p, c)) = extract_preview_pair_from_json(&val) {
                    let key = format!("{}||{}", p.trim(), c.trim());
                    if !seen.insert(key) {
                        duplicates += 1;
                    }
                    if samples.len() < cap_samples {
                        samples.push((p, c));
                    }
                }
            }
        }
        return Ok(DatasetSamplePreview {
            total_rows,
            duplicate_count: duplicates,
            samples,
        });
    }

    let (input_rows, _malformed, objects) = extract_raw_sft_json_rows(path)?;
    let mut seen = std::collections::HashSet::new();
    let mut duplicates = 0_usize;
    let mut samples = Vec::new();
    for val in objects.iter().take(SCAN_CAP) {
        if let Some((p, c)) = extract_preview_pair_from_json(val) {
            let key = format!("{}||{}", p.trim(), c.trim());
            if !seen.insert(key) {
                duplicates += 1;
            }
            if samples.len() < cap_samples {
                samples.push((p, c));
            }
        }
    }
    Ok(DatasetSamplePreview {
        total_rows: input_rows.max(objects.len()),
        duplicate_count: duplicates,
        samples,
    })
}
