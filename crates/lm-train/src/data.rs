//! Dataset loaders for Causal LM SFT (with assistant-only loss masking), DPO preference pairs,
//! and generative GRPO/RLOO prompt-verifier records.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use parquet::{
    file::reader::{FileReader, SerializedFileReader},
    record::{Field as ParquetField, Row as ParquetRow},
};
use serde::{Deserialize, Serialize};
use tensa_ops::CCE_IGNORE_INDEX;
use tokenizers::Tokenizer;

use crate::{
    error::{LmTrainError, Result},
    template::ChatTemplate,
    tok_cache::{TokenizedDataset, is_tok_safetensors_path},
};

const MAX_DATASET_BYTES: u64 = 256 * 1024 * 1024;

/// Tokenized causal next-token prediction example with exact per-position loss masking.
///
/// For input sequence `input_ids[0..S]`, position `t` predicts `targets[t]`:
/// - `targets[t] = input_ids[t + 1]` for supervised assistant tokens;
/// - `targets[t] = CCE_IGNORE_INDEX` (`u32::MAX`) for prompt/system tokens and the final token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalExample {
    /// Input token IDs (`[S]`, length `>= 2`).
    pub input_ids: Vec<u32>,
    /// Next-token prediction targets (`[S]`, masked prompt positions set to `CCE_IGNORE_INDEX`).
    pub targets: Vec<u32>,
}

impl CausalExample {
    /// Builds a supervised [`CausalExample`] from separate prompt and completion token slices,
    /// masking every prompt token (`CCE_IGNORE_INDEX`) and supervising only completion tokens
    /// (plus optional trailing EOS).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] if `completion_ids` is empty or the combined length
    /// is `< 2`.
    pub fn from_prompt_completion(
        prompt_ids: &[u32],
        completion_ids: &[u32],
        max_seq_len: usize,
    ) -> Result<Self> {
        if completion_ids.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "completion_ids must not be empty".to_owned(),
            ));
        }
        let mut input_ids = Vec::with_capacity(prompt_ids.len() + completion_ids.len());
        input_ids.extend_from_slice(prompt_ids);
        input_ids.extend_from_slice(completion_ids);
        if max_seq_len >= 2 && input_ids.len() > max_seq_len {
            input_ids.truncate(max_seq_len);
        }
        let s = input_ids.len();
        if s < 2 {
            return Err(LmTrainError::InvalidInput(
                "sequence must contain at least 2 tokens".to_owned(),
            ));
        }
        let mut targets = vec![CCE_IGNORE_INDEX; s];
        // Position `t` predicts `input_ids[t + 1]`. Completion starts at `prompt_ids.len()`,
        // so the first position predicting a completion token is
        // `prompt_ids.len().saturating_sub(1)`.
        let start_pos = prompt_ids.len().saturating_sub(1);
        for t in start_pos..(s - 1) {
            if let Some(next_tok) = input_ids.get(t + 1).copied()
                && let Some(slot) = targets.get_mut(t)
            {
                *slot = next_tok;
            }
        }
        Ok(Self { input_ids, targets })
    }

    /// Number of tokens in this sequence (`S`).
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.input_ids.len()
    }

    /// Number of supervised (non-masked) target positions.
    #[must_use]
    pub fn supervised_tokens(&self) -> usize {
        self.targets
            .iter()
            .filter(|&&t| t != CCE_IGNORE_INDEX)
            .count()
    }
}

/// One chat turn in OpenAI `messages` JSONL format.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct ChatMessage {
    /// Role (`"system"`, `"user"`, `"assistant"`).
    pub role: String,
    /// Message text content.
    pub content: String,
}

/// Auto-detected dataset kind used by `tensa train auto` and Studio upload wizards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectedDatasetKind {
    /// Supervised fine-tuning (OpenAI messages, ShareGPT, Alpaca, prompt/completion, CSV/TSV).
    Sft,
    /// Preference optimization (`prompt`, `chosen`, `rejected`).
    Dpo,
    /// Verifiable RL (`prompt`, `answer` without long supervised completion).
    Grpo,
    /// Speech-to-text audio-transcript pairs (`audio`, `text`).
    Asr,
    /// Listwise candidate reranking groups (`candidates`, `gold_idx`).
    Reranker,
    /// Plain text or Markdown documents (folder of `.md`/`.txt` or `{"text": "..."}` JSONL).
    TextCorpus,
}

/// ShareGPT turn (`{"from": "human"|"gpt"|"system", "value": "..."}`).
#[derive(Debug, Clone, Deserialize)]
struct ShareGptTurn {
    from: String,
    value: String,
}

/// Flexible SFT JSONL row supporting OpenAI `messages`, ShareGPT `conversations`, Alpaca
/// `instruction/input/output`, `prompt/completion` (with `question/answer` & `user/assistant`
/// aliases), and plain `text` continuation rows.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum RawSftRow {
    Messages {
        messages: Vec<ChatMessage>,
    },
    ShareGpt {
        conversations: Vec<ShareGptTurn>,
    },
    Alpaca {
        instruction: String,
        #[serde(default)]
        input: String,
        output: String,
    },
    PromptCompletion {
        #[serde(alias = "question", alias = "input", alias = "user")]
        prompt: String,
        #[serde(
            alias = "answer",
            alias = "output",
            alias = "assistant",
            alias = "response"
        )]
        completion: String,
    },
    PlainText {
        text: String,
    },
}

/// Tokenized DPO preference pair `(chosen, rejected)` sharing the same prompt prefix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DpoExample {
    /// Preferred response sequence (prompt masked via `CCE_IGNORE_INDEX`).
    pub chosen: CausalExample,
    /// Dispreferred response sequence (prompt masked via `CCE_IGNORE_INDEX`).
    pub rejected: CausalExample,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum DpoSide {
    Text(String),
    Messages(Vec<ChatMessage>),
}

#[derive(Debug, Deserialize)]
struct RawDpoRow {
    #[serde(default)]
    prompt: String,
    chosen: DpoSide,
    rejected: DpoSide,
}

/// Prompt + expected answer/verifier metadata for generative GRPO / RLOO training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrpoPromptExample {
    /// Raw rendered prompt string.
    pub prompt: String,
    /// Pre-tokenized prompt IDs.
    pub prompt_ids: Vec<u32>,
    /// Ground-truth answer string used by built-in exact/substring/numeric verifiers.
    pub answer: String,
}

#[derive(Debug, Deserialize)]
struct RawGrpoRow {
    #[serde(alias = "question")]
    prompt: String,
    #[serde(default)]
    answer: String,
}

fn parquet_field_to_json(field: &ParquetField) -> serde_json::Value {
    match field {
        ParquetField::Null => serde_json::Value::Null,
        ParquetField::Bool(v) => serde_json::Value::Bool(*v),
        ParquetField::Byte(v) => serde_json::Value::from(*v),
        ParquetField::Short(v) => serde_json::Value::from(*v),
        ParquetField::Int(v) => serde_json::Value::from(*v),
        ParquetField::Long(v) => serde_json::Value::from(*v),
        ParquetField::UByte(v) => serde_json::Value::from(*v),
        ParquetField::UShort(v) => serde_json::Value::from(*v),
        ParquetField::UInt(v) => serde_json::Value::from(*v),
        ParquetField::ULong(v) => serde_json::Value::from(*v),
        ParquetField::Float(v) => serde_json::Number::from_f64(f64::from(*v))
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        ParquetField::Double(v) => serde_json::Number::from_f64(*v)
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        ParquetField::Str(s) => serde_json::Value::String(s.clone()),
        ParquetField::Bytes(b) => std::str::from_utf8(b.data())
            .map_or(serde_json::Value::Null, |s| {
                serde_json::Value::String(s.to_owned())
            }),
        ParquetField::Group(row) => parquet_row_to_json(row),
        ParquetField::ListInternal(list) => {
            serde_json::Value::Array(list.elements().iter().map(parquet_field_to_json).collect())
        }
        ParquetField::MapInternal(map) => {
            let mut obj = serde_json::Map::new();
            for (k, v) in map.entries() {
                if let ParquetField::Str(key) = k {
                    obj.insert(key.clone(), parquet_field_to_json(v));
                }
            }
            serde_json::Value::Object(obj)
        }
        _ => serde_json::Value::Null,
    }
}

fn parquet_row_to_json(row: &ParquetRow) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    for (name, field) in row.get_column_iter() {
        if !matches!(field, ParquetField::Null) {
            obj.insert(name.clone(), parquet_field_to_json(field));
        }
    }
    serde_json::Value::Object(obj)
}

#[allow(clippy::disallowed_methods)]
fn collect_parquet_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let meta = std::fs::metadata(path)?;
    if meta.is_file() {
        let is_pq = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("parquet"));
        return Ok(if is_pq {
            vec![path.to_path_buf()]
        } else {
            Vec::new()
        });
    }
    if meta.is_dir() {
        let mut shards: Vec<PathBuf> = std::fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
            })
            .collect();
        shards.sort();
        return Ok(shards);
    }
    Ok(Vec::new())
}

/// Counts total rows across a `.parquet` file or directory of `.parquet` shards by reading only
/// Parquet file footers (`O(1)` per shard, zero row decompression).
///
/// Returns `Ok(None)` when `path` is not a Parquet file or directory containing `.parquet` shards.
///
/// # Errors
///
/// Returns [`LmTrainError`] if a Parquet shard cannot be opened or its footer is corrupt.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn count_parquet_rows(path: &Path) -> Result<Option<usize>> {
    let shards = collect_parquet_shards(path)?;
    if shards.is_empty() {
        return Ok(None);
    }
    let mut total = 0_usize;
    for shard in shards {
        let file = std::fs::File::open(&shard)?;
        let reader = SerializedFileReader::new(file).map_err(|e| {
            LmTrainError::InvalidInput(format!("parquet `{}` footer error: {e}", shard.display()))
        })?;
        let rows = usize::try_from(reader.metadata().file_metadata().num_rows()).map_err(|_| {
            LmTrainError::InvalidInput(format!("parquet `{}` row count overflow", shard.display()))
        })?;
        total = total.saturating_add(rows);
    }
    Ok(Some(total))
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn for_each_parquet_row_json<F>(path: &Path, mut f: F) -> Result<()>
where
    F: FnMut(usize, serde_json::Value) -> Result<()>,
{
    let shards = collect_parquet_shards(path)?;
    if shards.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "no .parquet files found at `{}`",
            path.display()
        )));
    }
    let mut row_idx = 0_usize;
    for shard in shards {
        let file = std::fs::File::open(&shard)?;
        let reader = SerializedFileReader::new(file).map_err(|e| {
            LmTrainError::InvalidInput(format!("parquet `{}` open error: {e}", shard.display()))
        })?;
        let iter = reader.get_row_iter(None).map_err(|e| {
            LmTrainError::InvalidInput(format!("parquet `{}` row iter error: {e}", shard.display()))
        })?;
        for row_res in iter {
            let row = row_res.map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "parquet `{}` row {} decode error: {e}",
                    shard.display(),
                    row_idx + 1
                ))
            })?;
            f(row_idx, parquet_row_to_json(&row))?;
            row_idx += 1;
        }
    }
    Ok(())
}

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

/// Minimal RFC-4180 CSV/TSV parser supporting quoted fields, escaped quotes `""`, and embedded
/// newlines without adding external crate dependencies.
fn parse_delimited_table(input: &str, delim: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut cur_row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else if ch == '"' && field.is_empty() {
            in_quotes = true;
        } else if ch == delim {
            cur_row.push(std::mem::take(&mut field));
        } else if ch == '\n' {
            if field.ends_with('\r') {
                field.pop();
            }
            cur_row.push(std::mem::take(&mut field));
            if cur_row.iter().any(|c| !c.trim().is_empty()) {
                rows.push(std::mem::take(&mut cur_row));
            } else {
                cur_row.clear();
            }
        } else {
            field.push(ch);
        }
    }
    if field.ends_with('\r') {
        field.pop();
    }
    if !field.is_empty() || !cur_row.is_empty() {
        cur_row.push(field);
        if cur_row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(cur_row);
        }
    }
    rows
}

fn chunk_plain_text(
    text: &str,
    tokenizer: &Tokenizer,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<CausalExample>> {
    let mut ids = encode_text(tokenizer, text.trim(), true)?;
    if let Some(eos) = eos_token_id
        && ids.last().copied() != Some(eos)
    {
        ids.push(eos);
    }
    if ids.len() < 2 {
        return Ok(Vec::new());
    }
    let window = max_seq_len.max(16);
    let stride = (window * 3 / 4).max(8);
    let mut out = Vec::new();
    let mut start = 0_usize;
    while start < ids.len() {
        let end = (start + window).min(ids.len());
        let slice = &ids[start..end];
        if slice.len() >= 2 {
            let mut targets = vec![CCE_IGNORE_INDEX; slice.len()];
            targets[..(slice.len() - 1)].copy_from_slice(&slice[1..]);
            out.push(CausalExample {
                input_ids: slice.to_vec(),
                targets,
            });
        }
        if end == ids.len() {
            break;
        }
        start += stride;
    }
    Ok(out)
}

fn convert_sft_row(
    row: RawSftRow,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<CausalExample>> {
    match row {
        RawSftRow::Messages { messages } => {
            let ex = if template.is_fallback() && template.system_prompt().is_none() {
                tokenize_chat_messages(tokenizer, &messages, max_seq_len)?
            } else {
                template.tokenize_messages_with_mask(tokenizer, &messages, max_seq_len)?
            };
            Ok(vec![ex])
        }
        RawSftRow::ShareGpt { conversations } => {
            let messages: Vec<ChatMessage> = conversations
                .into_iter()
                .map(|t| {
                    let role = match t.from.trim().to_ascii_lowercase().as_str() {
                        "human" | "user" => "user",
                        "gpt" | "assistant" | "model" | "bot" => "assistant",
                        "system" => "system",
                        other => other,
                    }
                    .to_owned();
                    ChatMessage {
                        role,
                        content: t.value,
                    }
                })
                .collect();
            let ex = if template.is_fallback() && template.system_prompt().is_none() {
                tokenize_chat_messages(tokenizer, &messages, max_seq_len)?
            } else {
                template.tokenize_messages_with_mask(tokenizer, &messages, max_seq_len)?
            };
            Ok(vec![ex])
        }
        RawSftRow::Alpaca {
            instruction,
            input,
            output,
        } => {
            let user_msg = if input.trim().is_empty() {
                instruction
            } else {
                format!("{instruction}\n\n{input}")
            };
            let messages = vec![
                ChatMessage {
                    role: "user".to_owned(),
                    content: user_msg,
                },
                ChatMessage {
                    role: "assistant".to_owned(),
                    content: output,
                },
            ];
            let ex = if template.is_fallback() && template.system_prompt().is_none() {
                tokenize_chat_messages(tokenizer, &messages, max_seq_len)?
            } else {
                template.tokenize_messages_with_mask(tokenizer, &messages, max_seq_len)?
            };
            Ok(vec![ex])
        }
        RawSftRow::PromptCompletion { prompt, completion } => {
            if !template.is_fallback() || template.system_prompt().is_some() {
                let messages = vec![
                    ChatMessage {
                        role: "user".to_owned(),
                        content: prompt,
                    },
                    ChatMessage {
                        role: "assistant".to_owned(),
                        content: completion,
                    },
                ];
                return Ok(vec![template.tokenize_messages_with_mask(
                    tokenizer,
                    &messages,
                    max_seq_len,
                )?]);
            }
            let p_ids = encode_text(tokenizer, &prompt, true)?;
            let mut c_ids = encode_text(tokenizer, &completion, false)?;
            if let Some(eos) = eos_token_id
                && c_ids.last().copied() != Some(eos)
            {
                c_ids.push(eos);
            }
            Ok(vec![CausalExample::from_prompt_completion(
                &p_ids,
                &c_ids,
                max_seq_len,
            )?])
        }
        RawSftRow::PlainText { text } => {
            chunk_plain_text(&text, tokenizer, eos_token_id, max_seq_len)
        }
    }
}

/// Loads an SFT dataset from `*.tok.safetensors` (`mmap`), `.parquet` (single file or directory
/// of shards), `.jsonl` (OpenAI `messages`, ShareGPT `conversations`, Alpaca
/// `instruction/input/output`, `prompt/completion`, or plain `text`), `.csv`/`.tsv`, `.md`/`.txt`,
/// or a directory of `.jsonl`/`.csv`/`.md`/`.txt` files.
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed files or zero valid examples.
#[allow(clippy::disallowed_methods)]
pub fn load_sft_dataset(
    path: &Path,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<CausalExample>> {
    if is_tok_safetensors_path(path) {
        let mapped = TokenizedDataset::open_mmap(path)?;
        return Ok(mapped.all_examples());
    }

    let pq_shards = collect_parquet_shards(path)?;
    if !pq_shards.is_empty() {
        let mut out = Vec::new();
        for_each_parquet_row_json(path, |idx, val| {
            let row: RawSftRow = serde_json::from_value(val).map_err(|e| {
                LmTrainError::InvalidInput(format!("SFT Parquet row {}: {e}", idx + 1))
            })?;
            for ex in convert_sft_row(row, tokenizer, template, eos_token_id, max_seq_len)? {
                if ex.supervised_tokens() > 0 {
                    out.push(ex);
                }
            }
            Ok(())
        })?;
        if out.is_empty() {
            return Err(LmTrainError::InvalidInput(format!(
                "Parquet SFT dataset `{}` yielded zero valid examples",
                path.display()
            )));
        }
        return Ok(out);
    }

    let meta = std::fs::metadata(path)?;
    let mut out = Vec::new();
    if meta.is_dir() {
        let mut structured: Vec<PathBuf> = std::fs::read_dir(path)?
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
        structured.sort();
        if !structured.is_empty() {
            for shard in structured {
                out.extend(load_sft_dataset(
                    &shard,
                    tokenizer,
                    template,
                    eos_token_id,
                    max_seq_len,
                )?);
            }
            return Ok(out);
        }

        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "md" | "txt"))
            })
            .collect();
        files.sort();
        for f in files {
            let text = read_bounded_jsonl(&f)?;
            out.extend(chunk_plain_text(
                &text,
                tokenizer,
                eos_token_id,
                max_seq_len,
            )?);
        }
        if out.is_empty() {
            return Err(LmTrainError::InvalidInput(format!(
                "directory `{}` contains no readable dataset files",
                path.display()
            )));
        }
        return Ok(out);
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if matches!(ext.as_str(), "md" | "txt") {
        let text = read_bounded_jsonl(path)?;
        out.extend(chunk_plain_text(
            &text,
            tokenizer,
            eos_token_id,
            max_seq_len,
        )?);
    } else if matches!(ext.as_str(), "csv" | "tsv") {
        let text = read_bounded_jsonl(path)?;
        let delim = if ext == "tsv" { '\t' } else { ',' };
        let rows = parse_delimited_table(&text, delim);
        let Some((header, data_rows)) = rows.split_first() else {
            return Err(LmTrainError::InvalidInput(format!(
                "delimited dataset `{}` is empty",
                path.display()
            )));
        };
        let cols: Vec<String> = header
            .iter()
            .map(|c| c.trim().to_ascii_lowercase())
            .collect();
        let find_col = |names: &[&str]| cols.iter().position(|c| names.contains(&c.as_str()));
        let inst_col = find_col(&["instruction"]);
        let input_col = find_col(&["input"]);
        let prompt_col = find_col(&["prompt", "question", "user", "input"]);
        let comp_col = find_col(&["completion", "output", "answer", "assistant", "response"]);
        let text_col = find_col(&["text", "content"]);

        for row in data_rows {
            let cell = |idx: usize| row.get(idx).map(|s| s.as_str()).unwrap_or("").to_owned();
            let parsed = if let (Some(ic), Some(oc)) = (inst_col, comp_col) {
                RawSftRow::Alpaca {
                    instruction: cell(ic),
                    input: input_col.map(cell).unwrap_or_default(),
                    output: cell(oc),
                }
            } else if let (Some(pc), Some(cc)) = (prompt_col, comp_col) {
                RawSftRow::PromptCompletion {
                    prompt: cell(pc),
                    completion: cell(cc),
                }
            } else if let Some(tc) = text_col {
                RawSftRow::PlainText { text: cell(tc) }
            } else if row.len() >= 2 {
                RawSftRow::PromptCompletion {
                    prompt: cell(0),
                    completion: cell(1),
                }
            } else {
                continue;
            };
            for ex in convert_sft_row(parsed, tokenizer, template, eos_token_id, max_seq_len)? {
                if ex.supervised_tokens() > 0 {
                    out.push(ex);
                }
            }
        }
    } else {
        let text = read_bounded_jsonl(path)?;
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let row: RawSftRow = serde_json::from_str(trimmed).map_err(|e| {
                LmTrainError::InvalidInput(format!("SFT JSONL line {}: {e}", idx + 1))
            })?;
            for ex in convert_sft_row(row, tokenizer, template, eos_token_id, max_seq_len)? {
                if ex.supervised_tokens() > 0 {
                    out.push(ex);
                }
            }
        }
    }
    if out.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "SFT dataset `{}` yielded zero valid examples",
            path.display()
        )));
    }
    Ok(out)
}

/// Reads raw JSON object rows from `.parquet` (file or directory of shards), `.csv`, `.tsv`,
/// `.jsonl`, or a directory of structured shards for dataset cleaning and deduplication.
///
/// Returns `(total_input_rows, malformed_rows, valid_json_objects)`.
#[allow(clippy::disallowed_methods)]
pub(crate) fn extract_raw_sft_json_rows(
    path: &Path,
) -> Result<(usize, usize, Vec<serde_json::Value>)> {
    if is_tok_safetensors_path(path) {
        return Err(LmTrainError::InvalidInput(
            "cannot export raw JSONL from a pre-tokenized `.tok.safetensors` cache; pass the \
             original `.parquet`/`.jsonl`/`.csv` source"
                .to_owned(),
        ));
    }
    let pq_shards = collect_parquet_shards(path)?;
    if !pq_shards.is_empty() {
        let mut input_rows = 0_usize;
        let mut malformed = 0_usize;
        let mut rows = Vec::new();
        for_each_parquet_row_json(path, |_idx, val| {
            input_rows += 1;
            if val.is_object() {
                rows.push(val);
            } else {
                malformed += 1;
            }
            Ok(())
        })?;
        return Ok((input_rows, malformed, rows));
    }

    let meta = std::fs::metadata(path)?;
    if meta.is_dir() {
        let mut structured: Vec<PathBuf> = std::fs::read_dir(path)?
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
        structured.sort();
        let mut total_in = 0_usize;
        let mut total_bad = 0_usize;
        let mut all_rows = Vec::new();
        for shard in structured {
            let (i, b, r) = extract_raw_sft_json_rows(&shard)?;
            total_in = total_in.saturating_add(i);
            total_bad = total_bad.saturating_add(b);
            all_rows.extend(r);
        }
        return Ok((total_in, total_bad, all_rows));
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if matches!(ext.as_str(), "csv" | "tsv") {
        let text = read_bounded_jsonl(path)?;
        let delim = if ext == "tsv" { '\t' } else { ',' };
        let table = parse_delimited_table(&text, delim);
        let Some((header, data_rows)) = table.split_first() else {
            return Ok((0, 0, Vec::new()));
        };
        let cols: Vec<String> = header
            .iter()
            .map(|c| c.trim().to_ascii_lowercase())
            .collect();
        let find_col = |names: &[&str]| cols.iter().position(|c| names.contains(&c.as_str()));
        let inst_col = find_col(&["instruction"]);
        let input_col = find_col(&["input"]);
        let prompt_col = find_col(&["prompt", "question", "user", "input"]);
        let comp_col = find_col(&["completion", "output", "answer", "assistant", "response"]);
        let text_col = find_col(&["text", "content"]);

        let mut input_rows = 0_usize;
        let mut malformed = 0_usize;
        let mut out_rows = Vec::with_capacity(data_rows.len());
        for row in data_rows {
            input_rows += 1;
            let cell = |idx: usize| row.get(idx).map(|s| s.as_str()).unwrap_or("").to_owned();
            let obj = if let (Some(ic), Some(oc)) = (inst_col, comp_col) {
                let inst = cell(ic);
                let out_s = cell(oc);
                if inst.trim().is_empty() || out_s.trim().is_empty() {
                    malformed += 1;
                    continue;
                }
                serde_json::json!({
                    "instruction": inst,
                    "input": input_col.map(cell).unwrap_or_default(),
                    "output": out_s,
                })
            } else if let (Some(pc), Some(cc)) = (prompt_col, comp_col) {
                let p = cell(pc);
                let c = cell(cc);
                if p.trim().is_empty() || c.trim().is_empty() {
                    malformed += 1;
                    continue;
                }
                serde_json::json!({"prompt": p, "completion": c})
            } else if let Some(tc) = text_col {
                let t = cell(tc);
                if t.trim().is_empty() {
                    malformed += 1;
                    continue;
                }
                serde_json::json!({"text": t})
            } else if row.len() >= 2 && !cell(0).trim().is_empty() && !cell(1).trim().is_empty() {
                serde_json::json!({"prompt": cell(0), "completion": cell(1)})
            } else {
                malformed += 1;
                continue;
            };
            out_rows.push(obj);
        }
        return Ok((input_rows, malformed, out_rows));
    }

    let text = read_bounded_jsonl(path)?;
    let mut input_rows = 0_usize;
    let mut malformed = 0_usize;
    let mut out_rows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        input_rows += 1;
        match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(val) if val.is_object() => out_rows.push(val),
            _ => malformed += 1,
        }
    }
    Ok((input_rows, malformed, out_rows))
}

/// Tokenizes one raw SFT JSON object with no truncation (`max_seq_len = 0`) so cleaners can audit
/// true sequence lengths and drop overlong rows when `--drop-truncated` is enabled.
pub(crate) fn tokenize_raw_json_value(
    val: &serde_json::Value,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    eos_token_id: Option<u32>,
) -> Result<Vec<CausalExample>> {
    let row: RawSftRow = serde_json::from_value(val.clone())
        .map_err(|e| LmTrainError::InvalidInput(format!("SFT row schema error: {e}")))?;
    convert_sft_row(row, tokenizer, template, eos_token_id, 0)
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

/// Fast head-streaming preview summary returned by [`preview_dataset_samples`].
#[derive(Debug, Clone)]
pub struct DatasetSamplePreview {
    /// Total readable rows in the dataset (`O(1)` footer count for Parquet).
    pub total_rows: usize,
    /// Duplicate rows observed within the head preview window.
    pub duplicate_count: usize,
    /// Up to `max_samples` `(prompt, completion)` preview pairs.
    pub samples: Vec<(String, String)>,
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

#[allow(clippy::disallowed_methods)]
fn read_bounded_jsonl(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() {
        return Err(LmTrainError::InvalidInput(format!(
            "`{}` is not a regular file",
            path.display()
        )));
    }
    if meta.len() > MAX_DATASET_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "`{}` exceeds max dataset size ({MAX_DATASET_BYTES} bytes)",
            path.display()
        )));
    }
    Ok(std::fs::read_to_string(path)?)
}

fn encode_text(tokenizer: &Tokenizer, text: &str, add_special: bool) -> Result<Vec<u32>> {
    let enc = tokenizer
        .encode(text, add_special)
        .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?;
    Ok(enc.get_ids().to_vec())
}

/// Renders a single chat turn in ChatML format (`<|im_start|>role\ncontent<|im_end|>\n`).
fn format_chat_turn(role: &str, content: &str, close: bool) -> String {
    if close {
        format!("<|im_start|>{role}\n{content}<|im_end|>\n")
    } else {
        format!("<|im_start|>{role}\n{content}")
    }
}

/// Tokenizes a multi-turn `messages` list with exact assistant-only loss masking.
///
/// # Errors
///
/// Returns [`LmTrainError`] if there are no assistant turns or tokenization fails.
pub fn tokenize_chat_messages(
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    max_seq_len: usize,
) -> Result<CausalExample> {
    if messages.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "chat messages list must not be empty".to_owned(),
        ));
    }
    let mut input_ids: Vec<u32> = Vec::new();
    let mut is_assistant_tok: Vec<bool> = Vec::new();

    for msg in messages {
        if msg.role == "assistant" {
            let header = format_chat_turn("assistant", "", false);
            let h_ids = encode_text(tokenizer, &header, false)?;
            input_ids.extend_from_slice(&h_ids);
            is_assistant_tok.resize(input_ids.len(), false);

            let body = format!("{}<|im_end|>\n", msg.content);
            let b_ids = encode_text(tokenizer, &body, false)?;
            input_ids.extend_from_slice(&b_ids);
            is_assistant_tok.resize(input_ids.len(), true);
        } else {
            let turn = format_chat_turn(&msg.role, &msg.content, true);
            let t_ids = encode_text(tokenizer, &turn, false)?;
            input_ids.extend_from_slice(&t_ids);
            is_assistant_tok.resize(input_ids.len(), false);
        }
    }

    if max_seq_len >= 2 && input_ids.len() > max_seq_len {
        input_ids.truncate(max_seq_len);
        is_assistant_tok.truncate(max_seq_len);
    }
    let s = input_ids.len();
    if s < 2 {
        return Err(LmTrainError::InvalidInput(
            "tokenized chat sequence has < 2 tokens".to_owned(),
        ));
    }
    let mut targets = vec![CCE_IGNORE_INDEX; s];
    let mut sup = 0_usize;
    for t in 0..(s - 1) {
        if is_assistant_tok.get(t + 1).copied().unwrap_or(false)
            && let Some(next_id) = input_ids.get(t + 1).copied()
            && let Some(slot) = targets.get_mut(t)
        {
            *slot = next_id;
            sup += 1;
        }
    }
    if sup == 0 {
        return Err(LmTrainError::InvalidInput(
            "chat example has zero supervised assistant tokens (check max_seq_len or assistant \
             turn)"
                .to_owned(),
        ));
    }
    Ok(CausalExample { input_ids, targets })
}

/// Loads SFT data using an explicit [`ChatTemplate`] (`tokenizer_config.json` /
/// `chat_template.jinja`), supporting `.jsonl` (OpenAI, ShareGPT, Alpaca, prompt/completion, plain
/// text), `.csv`/`.tsv`, and `.md`/`.txt` files or directories.
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed data or empty dataset.
pub fn load_sft_jsonl_with_template(
    path: &Path,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<CausalExample>> {
    load_sft_dataset(path, tokenizer, template, eos_token_id, max_seq_len)
}

/// Loads SFT JSONL using the default ChatML template (`{"messages": [...]}` or
/// `{"prompt": "...", "completion": "..."}`).
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed JSONL or empty dataset.
pub fn load_sft_jsonl(
    path: &Path,
    tokenizer: &Tokenizer,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<CausalExample>> {
    load_sft_jsonl_with_template(
        path,
        tokenizer,
        &ChatTemplate::fallback_chatml(),
        eos_token_id,
        max_seq_len,
    )
}

/// Packs variable-length example indices from any [`crate::SftDataset`] (`mmap` or in-memory)
/// into token-budgeted varlen micro-batches using Best-Fit Decreasing bin packing in `O(1)`
/// length lookup per example.
#[must_use]
pub fn pack_indices_by_token_budget<D: crate::tok_cache::SftDataset + ?Sized>(
    indices: &[usize],
    dataset: &D,
    token_budget: usize,
    max_seqs_per_pack: usize,
) -> Vec<Vec<usize>> {
    if indices.is_empty() {
        return Vec::new();
    }
    let budget = token_budget.max(1);
    let cap = max_seqs_per_pack.max(1);

    let mut sorted: Vec<(usize, usize)> = indices
        .iter()
        .filter_map(|&idx| dataset.seq_len(idx).map(|len| (idx, len)))
        .collect();
    sorted.sort_by_key(|a| std::cmp::Reverse(a.1));

    let mut bins: Vec<(usize, Vec<usize>)> = Vec::new();
    for (idx, len) in sorted {
        let mut best_bin: Option<(usize, usize)> = None;
        for (bi, (used, items)) in bins.iter().enumerate() {
            if items.len() < cap && used.saturating_add(len) <= budget {
                let slack = budget - (used + len);
                if best_bin.is_none_or(|(_, best_slack)| slack < best_slack) {
                    best_bin = Some((bi, slack));
                }
            }
        }
        if let Some((bi, _)) = best_bin {
            bins[bi].0 += len;
            bins[bi].1.push(idx);
        } else {
            bins.push((len, vec![idx]));
        }
    }

    bins.into_iter().map(|(_, items)| items).collect()
}

/// Packs variable-length example indices into token-budgeted varlen micro-batches using Best-Fit
/// Decreasing bin packing so every micro-batch stays strictly within `token_budget` (bounding peak
/// activation VRAM for 4k–16k sequences) while maximizing GPU utilization.
///
/// Any single sequence longer than `token_budget` is placed in its own 1-example bin rather than
/// dropped.
#[must_use]
pub fn pack_examples_by_token_budget(
    indices: &[usize],
    examples: &[CausalExample],
    token_budget: usize,
    max_seqs_per_pack: usize,
) -> Vec<Vec<usize>> {
    pack_indices_by_token_budget(indices, examples, token_budget, max_seqs_per_pack)
}

fn convert_dpo_row(
    row: RawDpoRow,
    tokenizer: &Tokenizer,
    template: Option<&ChatTemplate>,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<DpoExample> {
    let encode_side = |side: DpoSide| -> Result<CausalExample> {
        match side {
            DpoSide::Messages(msgs) => {
                if let Some(tmpl) = template
                    && (!tmpl.is_fallback() || tmpl.system_prompt().is_some())
                {
                    tmpl.tokenize_messages_with_mask(tokenizer, &msgs, max_seq_len)
                } else {
                    tokenize_chat_messages(tokenizer, &msgs, max_seq_len)
                }
            }
            DpoSide::Text(resp) => {
                if let Some(tmpl) = template
                    && (!tmpl.is_fallback() || tmpl.system_prompt().is_some())
                {
                    let msgs = vec![
                        ChatMessage {
                            role: "user".to_owned(),
                            content: row.prompt.clone(),
                        },
                        ChatMessage {
                            role: "assistant".to_owned(),
                            content: resp,
                        },
                    ];
                    return tmpl.tokenize_messages_with_mask(tokenizer, &msgs, max_seq_len);
                }
                let p_ids = encode_text(tokenizer, &row.prompt, true)?;
                let mut r_ids = encode_text(tokenizer, &resp, false)?;
                if let Some(eos) = eos_token_id
                    && r_ids.last().copied() != Some(eos)
                {
                    r_ids.push(eos);
                }
                CausalExample::from_prompt_completion(&p_ids, &r_ids, max_seq_len)
            }
        }
    };
    let chosen = encode_side(row.chosen)?;
    let rejected = encode_side(row.rejected)?;
    Ok(DpoExample { chosen, rejected })
}

/// Loads DPO preference data from `.jsonl` or `.parquet` (file or directory of shards) containing
/// `{"prompt": "...", "chosen": "...", "rejected": "..."}` or chat-message `chosen`/`rejected`
/// lists.
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed data or empty dataset.
#[allow(clippy::disallowed_methods)]
pub fn load_dpo_jsonl(
    path: &Path,
    tokenizer: &Tokenizer,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<DpoExample>> {
    load_dpo_dataset_inner(path, tokenizer, None, eos_token_id, max_seq_len)
}

/// Loads DPO preference data using the model's [`ChatTemplate`] (including any configured system
/// prompt) so preference pairs match serving chat formatting token-for-token.
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed data or empty dataset.
#[allow(clippy::disallowed_methods)]
pub fn load_dpo_dataset(
    path: &Path,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<DpoExample>> {
    load_dpo_dataset_inner(path, tokenizer, Some(template), eos_token_id, max_seq_len)
}

#[allow(clippy::disallowed_methods)]
fn load_dpo_dataset_inner(
    path: &Path,
    tokenizer: &Tokenizer,
    template: Option<&ChatTemplate>,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<DpoExample>> {
    let pq_shards = collect_parquet_shards(path)?;
    if !pq_shards.is_empty() {
        let mut out = Vec::new();
        for_each_parquet_row_json(path, |idx, val| {
            let row: RawDpoRow = serde_json::from_value(val).map_err(|e| {
                LmTrainError::InvalidInput(format!("DPO Parquet row {}: {e}", idx + 1))
            })?;
            out.push(convert_dpo_row(
                row,
                tokenizer,
                template,
                eos_token_id,
                max_seq_len,
            )?);
            Ok(())
        })?;
        if out.is_empty() {
            return Err(LmTrainError::InvalidInput(format!(
                "DPO Parquet dataset `{}` yielded zero valid examples",
                path.display()
            )));
        }
        return Ok(out);
    }

    if path.is_dir() {
        let mut shards: Vec<PathBuf> = std::fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        matches!(e.to_ascii_lowercase().as_str(), "jsonl" | "json")
                    })
            })
            .collect();
        shards.sort();
        let mut out = Vec::new();
        for shard in shards {
            out.extend(load_dpo_dataset_inner(
                &shard,
                tokenizer,
                template,
                eos_token_id,
                max_seq_len,
            )?);
        }
        if out.is_empty() {
            return Err(LmTrainError::InvalidInput(format!(
                "DPO directory `{}` yielded zero valid examples",
                path.display()
            )));
        }
        return Ok(out);
    }

    let text = read_bounded_jsonl(path)?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: RawDpoRow = serde_json::from_str(trimmed)
            .map_err(|e| LmTrainError::InvalidInput(format!("DPO JSONL line {}: {e}", idx + 1)))?;
        out.push(convert_dpo_row(
            row,
            tokenizer,
            template,
            eos_token_id,
            max_seq_len,
        )?);
    }
    if out.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "DPO dataset `{}` yielded zero valid examples",
            path.display()
        )));
    }
    Ok(out)
}

fn encode_grpo_prompt_ids(
    tokenizer: &Tokenizer,
    template: Option<&ChatTemplate>,
    prompt: &str,
    max_prompt_len: usize,
) -> Result<Vec<u32>> {
    let mut prompt_ids = if let Some(tmpl) = template
        && (!tmpl.is_fallback() || tmpl.system_prompt().is_some())
    {
        let msgs = [ChatMessage {
            role: "user".to_owned(),
            content: prompt.to_owned(),
        }];
        tmpl.encode_generation_prompt(tokenizer, &msgs)?
    } else {
        encode_text(tokenizer, prompt, true)?
    };
    if max_prompt_len > 0 && prompt_ids.len() > max_prompt_len {
        prompt_ids.truncate(max_prompt_len);
    }
    Ok(prompt_ids)
}

/// Loads GRPO / RLOO prompt-verifier data from `.jsonl` or `.parquet` (file or directory of
/// shards) containing `{"prompt": "...", "answer": "..."}` (or `"question"`).
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed data or empty dataset.
#[allow(clippy::disallowed_methods)]
pub fn load_grpo_jsonl(
    path: &Path,
    tokenizer: &Tokenizer,
    max_prompt_len: usize,
) -> Result<Vec<GrpoPromptExample>> {
    load_grpo_dataset_inner(path, tokenizer, None, max_prompt_len)
}

/// Loads GRPO / RLOO prompt-verifier data formatted with the model's [`ChatTemplate`] (including
/// any configured system prompt) so rollouts match serving chat formatting token-for-token.
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed data or empty dataset.
#[allow(clippy::disallowed_methods)]
pub fn load_grpo_dataset(
    path: &Path,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    max_prompt_len: usize,
) -> Result<Vec<GrpoPromptExample>> {
    load_grpo_dataset_inner(path, tokenizer, Some(template), max_prompt_len)
}

#[allow(clippy::disallowed_methods)]
fn load_grpo_dataset_inner(
    path: &Path,
    tokenizer: &Tokenizer,
    template: Option<&ChatTemplate>,
    max_prompt_len: usize,
) -> Result<Vec<GrpoPromptExample>> {
    let pq_shards = collect_parquet_shards(path)?;
    if !pq_shards.is_empty() {
        let mut out = Vec::new();
        for_each_parquet_row_json(path, |idx, val| {
            let row: RawGrpoRow = serde_json::from_value(val).map_err(|e| {
                LmTrainError::InvalidInput(format!("GRPO Parquet row {}: {e}", idx + 1))
            })?;
            let prompt_ids =
                encode_grpo_prompt_ids(tokenizer, template, &row.prompt, max_prompt_len)?;
            if prompt_ids.is_empty() {
                return Err(LmTrainError::InvalidInput(format!(
                    "GRPO Parquet row {} encoded to empty prompt",
                    idx + 1
                )));
            }
            out.push(GrpoPromptExample {
                prompt: row.prompt,
                prompt_ids,
                answer: row.answer,
            });
            Ok(())
        })?;
        if out.is_empty() {
            return Err(LmTrainError::InvalidInput(format!(
                "GRPO Parquet dataset `{}` yielded zero valid examples",
                path.display()
            )));
        }
        return Ok(out);
    }

    if path.is_dir() {
        let mut shards: Vec<PathBuf> = std::fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        matches!(e.to_ascii_lowercase().as_str(), "jsonl" | "json")
                    })
            })
            .collect();
        shards.sort();
        let mut out = Vec::new();
        for shard in shards {
            out.extend(load_grpo_dataset_inner(
                &shard,
                tokenizer,
                template,
                max_prompt_len,
            )?);
        }
        if out.is_empty() {
            return Err(LmTrainError::InvalidInput(format!(
                "GRPO directory `{}` yielded zero valid examples",
                path.display()
            )));
        }
        return Ok(out);
    }

    let text = read_bounded_jsonl(path)?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: RawGrpoRow = serde_json::from_str(trimmed)
            .map_err(|e| LmTrainError::InvalidInput(format!("GRPO JSONL line {}: {e}", idx + 1)))?;
        let prompt_ids = encode_grpo_prompt_ids(tokenizer, template, &row.prompt, max_prompt_len)?;
        if prompt_ids.is_empty() {
            return Err(LmTrainError::InvalidInput(format!(
                "GRPO JSONL line {} encoded to empty prompt",
                idx + 1
            )));
        }
        out.push(GrpoPromptExample {
            prompt: row.prompt,
            prompt_ids,
            answer: row.answer,
        });
    }
    if out.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "GRPO dataset `{}` yielded zero valid examples",
            path.display()
        )));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_should_mask_prompt_and_supervise_completion_positions_accurately() {
        let ex = CausalExample::from_prompt_completion(&[10, 20, 30], &[40, 50, 2], 64)
            .expect("from_prompt_completion");
        assert_eq!(ex.input_ids, vec![10, 20, 30, 40, 50, 2]);
        // Position 2 (token 30) predicts 40; pos 3 predicts 50; pos 4 predicts 2; pos 5 ignored.
        assert_eq!(
            ex.targets,
            vec![
                CCE_IGNORE_INDEX,
                CCE_IGNORE_INDEX,
                40,
                50,
                2,
                CCE_IGNORE_INDEX
            ]
        );
        assert_eq!(ex.supervised_tokens(), 3);
    }

    #[test]
    fn test_should_pack_variable_length_examples_within_token_budget() {
        let mk = |len: usize| CausalExample {
            input_ids: vec![1; len],
            targets: vec![1; len],
        };
        let examples = vec![mk(90), mk(60), mk(40), mk(35), mk(120)];
        let packs = pack_examples_by_token_budget(&[0, 1, 2, 3, 4], &examples, 100, 4);
        let mut flat: Vec<usize> = packs.iter().flatten().copied().collect();
        flat.sort_unstable();
        assert_eq!(flat, vec![0, 1, 2, 3, 4]);
        assert_eq!(packs.len(), 4);
        for p in &packs {
            let total: usize = p.iter().map(|&i| examples[i].seq_len()).sum();
            if p.len() > 1 {
                assert!(total <= 100, "packed bin exceeded budget: {total}");
            }
        }
    }

    #[test]
    fn test_should_load_alpaca_sharegpt_csv_markdown_and_detect_dataset_kinds() {
        use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

        let vocab = [
            "<unk>",
            "hello",
            "world",
            "fix",
            "bug",
            "done",
            "answer",
            "42",
            "<|im_start|>",
            "<|im_end|>",
            "user",
            "assistant",
        ]
        .iter()
        .enumerate()
        .map(|(i, s)| ((*s).to_owned(), i as u32))
        .collect();
        let mut tok = Tokenizer::new(
            WordLevel::builder()
                .vocab(vocab)
                .unk_token("<unk>".to_owned())
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(Whitespace {}));

        let dir = tempfile::tempdir().unwrap();

        // 1. Mixed JSONL (Alpaca + ShareGPT + plain text)
        let mixed = dir.path().join("mixed.jsonl");
        std::fs::write(
            &mixed,
            concat!(
                "{\"instruction\":\"fix\",\"input\":\"bug\",\"output\":\"done\"}\n",
                "{\"conversations\":[{\"from\":\"human\",\"value\":\"hello\"},{\"from\":\"gpt\",\"\
                 value\":\"world\"}]}\n",
                "{\"text\":\"hello world fix bug done\"}\n"
            ),
        )
        .unwrap();
        assert_eq!(
            detect_dataset_kind(&mixed).unwrap(),
            DetectedDatasetKind::Sft
        );
        let exs = load_sft_jsonl(&mixed, &tok, None, 64).unwrap();
        assert_eq!(exs.len(), 3);

        // 2. CSV with quoted commas
        let csv = dir.path().join("pairs.csv");
        std::fs::write(&csv, "question,answer\n\"hello, world\",\"done\"\n").unwrap();
        assert_eq!(detect_dataset_kind(&csv).unwrap(), DetectedDatasetKind::Sft);
        let csv_exs = load_sft_jsonl(&csv, &tok, None, 64).unwrap();
        assert_eq!(csv_exs.len(), 1);

        // 3. Markdown folder
        let md_dir = dir.path().join("docs");
        std::fs::create_dir_all(&md_dir).unwrap();
        std::fs::write(md_dir.join("a.md"), "hello world fix bug done answer 42").unwrap();
        assert_eq!(
            detect_dataset_kind(&md_dir).unwrap(),
            DetectedDatasetKind::TextCorpus
        );
        let md_exs = load_sft_jsonl(&md_dir, &tok, None, 64).unwrap();
        assert_eq!(md_exs.len(), 1);

        // 4. DPO / GRPO / ASR detection
        let dpo = dir.path().join("dpo.jsonl");
        std::fs::write(
            &dpo,
            "{\"prompt\":\"p\",\"chosen\":\"a\",\"rejected\":\"b\"}\n",
        )
        .unwrap();
        assert_eq!(detect_dataset_kind(&dpo).unwrap(), DetectedDatasetKind::Dpo);

        let grpo = dir.path().join("grpo.jsonl");
        std::fs::write(&grpo, "{\"prompt\":\"2+2\",\"answer\":\"4\"}\n").unwrap();
        assert_eq!(
            detect_dataset_kind(&grpo).unwrap(),
            DetectedDatasetKind::Grpo
        );

        let asr = dir.path().join("asr.jsonl");
        std::fs::write(&asr, "{\"audio\":\"a.wav\",\"text\":\"hello\"}\n").unwrap();
        assert_eq!(detect_dataset_kind(&asr).unwrap(), DetectedDatasetKind::Asr);
    }

    #[test]
    #[allow(clippy::disallowed_types)]
    fn test_should_load_sft_dpo_grpo_from_native_parquet_and_sharded_dir() {
        use std::sync::Arc;

        use parquet::{
            data_type::ByteArray,
            file::{properties::WriterProperties, writer::SerializedFileWriter},
            schema::parser::parse_message_type,
        };
        use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

        let write_str_parquet = |path: &Path, cols: &[(&str, Vec<&str>)]| {
            let mut schema_str = String::from("message schema {\n");
            for (name, _) in cols {
                schema_str.push_str(&format!("  REQUIRED BINARY {name} (UTF8);\n"));
            }
            schema_str.push('}');
            let schema = Arc::new(parse_message_type(&schema_str).unwrap());
            let props = Arc::new(WriterProperties::builder().build());
            let file = std::fs::File::create(path).unwrap();
            let mut writer = SerializedFileWriter::new(file, schema, props).unwrap();
            let mut rg = writer.next_row_group().unwrap();
            for (_, values) in cols {
                let mut col = rg.next_column().unwrap().unwrap();
                let byte_arrays: Vec<ByteArray> =
                    values.iter().map(|s| ByteArray::from(*s)).collect();
                col.typed::<parquet::data_type::ByteArrayType>()
                    .write_batch(&byte_arrays, None, None)
                    .unwrap();
                col.close().unwrap();
            }
            rg.close().unwrap();
            writer.close().unwrap();
        };

        let vocab = [
            "<unk>", "hello", "world", "fix", "bug", "done", "yes", "no", "42",
        ]
        .iter()
        .enumerate()
        .map(|(i, s)| ((*s).to_owned(), i as u32))
        .collect();
        let mut tok = Tokenizer::new(
            WordLevel::builder()
                .vocab(vocab)
                .unk_token("<unk>".to_owned())
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(Whitespace {}));

        let dir = tempfile::tempdir().unwrap();

        // 1. Sharded Parquet directory for SFT + footer row count + tok cache roundtrip
        let sft_dir = dir.path().join("sft_shards");
        std::fs::create_dir_all(&sft_dir).unwrap();
        write_str_parquet(
            &sft_dir.join("train-00000.parquet"),
            &[
                ("prompt", vec!["hello", "fix"]),
                ("completion", vec!["world done", "bug done"]),
            ],
        );
        write_str_parquet(
            &sft_dir.join("train-00001.parquet"),
            &[
                ("prompt", vec!["hello world"]),
                ("completion", vec!["done 42"]),
            ],
        );
        assert_eq!(count_parquet_rows(&sft_dir).unwrap(), Some(3));
        assert_eq!(crate::plan::count_jsonl_examples(&sft_dir).unwrap(), 3);
        assert_eq!(
            detect_dataset_kind(&sft_dir).unwrap(),
            DetectedDatasetKind::Sft
        );
        let sft = load_sft_jsonl(&sft_dir, &tok, None, 64).unwrap();
        assert_eq!(sft.len(), 3);

        // Build mmap tok cache directly from Parquet shard dir
        let cache_dir = dir.path().join("tok_cache");
        let tpl = ChatTemplate::fallback_chatml();
        let (mapped, cache_path, hit1) = crate::tok_cache::load_or_build_tokenized_dataset(
            &sft_dir, &cache_dir, &tok, "t1", &tpl, "p1", None, 64,
        )
        .unwrap();
        assert!(!hit1);
        assert_eq!(mapped.len(), 3);
        assert_eq!(crate::plan::count_jsonl_examples(&cache_path).unwrap(), 3);
        // Load directly from `.tok.safetensors` through `load_sft_jsonl`
        let from_tok = load_sft_jsonl(&cache_path, &tok, None, 64).unwrap();
        assert_eq!(from_tok, sft);

        // 2. DPO Parquet
        let dpo_pq = dir.path().join("dpo.parquet");
        write_str_parquet(
            &dpo_pq,
            &[
                ("prompt", vec!["hello"]),
                ("chosen", vec!["world yes"]),
                ("rejected", vec!["bug no"]),
            ],
        );
        assert_eq!(
            detect_dataset_kind(&dpo_pq).unwrap(),
            DetectedDatasetKind::Dpo
        );
        let dpo = load_dpo_jsonl(&dpo_pq, &tok, None, 64).unwrap();
        assert_eq!(dpo.len(), 1);

        // 3. GRPO Parquet
        let grpo_pq = dir.path().join("grpo.parquet");
        write_str_parquet(
            &grpo_pq,
            &[("prompt", vec!["fix bug"]), ("answer", vec!["42"])],
        );
        assert_eq!(
            detect_dataset_kind(&grpo_pq).unwrap(),
            DetectedDatasetKind::Grpo
        );
        let grpo = load_grpo_jsonl(&grpo_pq, &tok, 64).unwrap();
        assert_eq!(grpo.len(), 1);
        assert_eq!(grpo[0].answer, "42");

        // 4. Fast head-streaming preview on Parquet (with duplicate detection) and
        //    `.tok.safetensors`
        let dup_pq = dir.path().join("dup.parquet");
        write_str_parquet(
            &dup_pq,
            &[
                ("prompt", vec!["hello", "hello", "fix bug"]),
                ("completion", vec!["world", "world", "done"]),
            ],
        );
        let prev = preview_dataset_samples(&dup_pq, 2).unwrap();
        assert_eq!(prev.total_rows, 3);
        assert_eq!(prev.duplicate_count, 1);
        assert_eq!(prev.samples.len(), 2);
        assert_eq!(prev.samples[0].0, "hello");
        assert_eq!(prev.samples[0].1, "world");

        let tok_prev = preview_dataset_samples(&cache_path, 2).unwrap();
        assert_eq!(tok_prev.total_rows, 3);
        assert_eq!(tok_prev.duplicate_count, 0);
        assert_eq!(tok_prev.samples.len(), 1);
    }

    #[test]
    fn test_should_apply_chat_template_to_prompt_completion_when_instruct_template_present() {
        use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};
        let vocab = [
            "<unk>",
            "hello",
            "world",
            "user",
            "assistant",
            "U:",
            "A:",
            "END",
        ]
        .iter()
        .enumerate()
        .map(|(i, s)| ((*s).to_owned(), i as u32))
        .collect();
        let mut tok = Tokenizer::new(
            WordLevel::builder()
                .vocab(vocab)
                .unk_token("<unk>".to_owned())
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(Whitespace {}));

        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("pairs.jsonl");
        std::fs::write(&src, "{\"prompt\":\"hello\",\"completion\":\"world\"}\n").unwrap();

        let raw_ex =
            load_sft_dataset(&src, &tok, &ChatTemplate::fallback_chatml(), None, 64).unwrap();
        let tpl = ChatTemplate::from_source(
            "{% for m in messages %}{% if m.role == 'user' %}U: {{ m.content }} {% else %}A: {{ \
             m.content }} END{% endif %}{% endfor %}{% if add_generation_prompt %}A: {% endif %}",
            "",
            "",
        )
        .unwrap();
        let templated_ex = load_sft_dataset(&src, &tok, &tpl, None, 64).unwrap();

        // Instruct template adds role prefix/suffix tokens while keeping only the assistant tokens
        // supervised, matching `CausalLmInferenceEngine::encode_chat_prompt`.
        assert!(templated_ex[0].seq_len() > raw_ex[0].seq_len());
        assert!(templated_ex[0].supervised_tokens() >= 1);
    }
}
