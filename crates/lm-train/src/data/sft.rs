use std::path::{Path, PathBuf};

use tensa_ops::CCE_IGNORE_INDEX;
use tokenizers::Tokenizer;

use super::{
    parquet_io::{
        collect_parquet_shards, encode_text, for_each_parquet_row_json, format_chat_turn,
        parse_delimited_table, read_bounded_jsonl,
    },
    types::{CausalExample, ChatMessage, RawSftRow},
};
use crate::{
    error::{LmTrainError, Result},
    template::ChatTemplate,
    tok_cache::{TokenizedDataset, is_tok_safetensors_path},
};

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
