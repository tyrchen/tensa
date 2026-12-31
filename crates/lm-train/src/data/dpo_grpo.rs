use std::path::{Path, PathBuf};

use tokenizers::Tokenizer;

use super::{
    parquet_io::{
        collect_parquet_shards, encode_text, for_each_parquet_row_json, read_bounded_jsonl,
    },
    sft::tokenize_chat_messages,
    types::{
        CausalExample, ChatMessage, DpoExample, DpoSide, GrpoPromptExample, RawDpoRow, RawGrpoRow,
    },
};
use crate::{
    error::{LmTrainError, Result},
    template::ChatTemplate,
};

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
