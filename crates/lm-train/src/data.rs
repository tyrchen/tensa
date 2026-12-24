//! Dataset loaders for Causal LM SFT (with assistant-only loss masking), DPO preference pairs,
//! and generative GRPO/RLOO prompt-verifier records.
#![forbid(unsafe_code)]

use std::path::Path;

use serde::{Deserialize, Serialize};
use tensa_ops::CCE_IGNORE_INDEX;
use tokenizers::Tokenizer;

use crate::{
    error::{LmTrainError, Result},
    template::ChatTemplate,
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
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    /// Role (`"system"`, `"user"`, `"assistant"`).
    pub role: String,
    /// Message text content.
    pub content: String,
}

/// Flexible SFT JSONL row supporting either `{"prompt", "completion"}` or `{"messages": [...]}`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum RawSftRow {
    Messages { messages: Vec<ChatMessage> },
    PromptCompletion { prompt: String, completion: String },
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
struct RawDpoRow {
    prompt: String,
    chosen: String,
    rejected: String,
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
    prompt: String,
    answer: String,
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

/// Loads SFT JSONL (`{"messages": [...]}` or `{"prompt": "...", "completion": "..."}`).
///
/// # Errors
/// Loads SFT JSONL using an explicit [`ChatTemplate`] (`tokenizer_config.json` /
/// `chat_template.jinja`) for multi-turn `messages` rows with exact assistant-only loss masking.
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed JSONL or empty dataset.
pub fn load_sft_jsonl_with_template(
    path: &Path,
    tokenizer: &Tokenizer,
    template: &ChatTemplate,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<CausalExample>> {
    let text = read_bounded_jsonl(path)?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: RawSftRow = serde_json::from_str(trimmed)
            .map_err(|e| LmTrainError::InvalidInput(format!("SFT JSONL line {}: {e}", idx + 1)))?;
        let ex = match row {
            RawSftRow::Messages { messages } => {
                if template.is_fallback() {
                    tokenize_chat_messages(tokenizer, &messages, max_seq_len)?
                } else {
                    template.tokenize_messages_with_mask(tokenizer, &messages, max_seq_len)?
                }
            }
            RawSftRow::PromptCompletion { prompt, completion } => {
                let p_ids = encode_text(tokenizer, &prompt, true)?;
                let mut c_ids = encode_text(tokenizer, &completion, false)?;
                if let Some(eos) = eos_token_id
                    && c_ids.last().copied() != Some(eos)
                {
                    c_ids.push(eos);
                }
                CausalExample::from_prompt_completion(&p_ids, &c_ids, max_seq_len)?
            }
        };
        if ex.supervised_tokens() > 0 {
            out.push(ex);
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
    if indices.is_empty() {
        return Vec::new();
    }
    let budget = token_budget.max(1);
    let cap = max_seqs_per_pack.max(1);

    // Sort descending by sequence length (Best-Fit Decreasing).
    let mut sorted: Vec<(usize, usize)> = indices
        .iter()
        .filter_map(|&idx| examples.get(idx).map(|ex| (idx, ex.seq_len())))
        .collect();
    sorted.sort_by_key(|a| std::cmp::Reverse(a.1));

    let mut bins: Vec<(usize, Vec<usize>)> = Vec::new();
    for (idx, len) in sorted {
        // Choose the bin with the smallest remaining slack that still fits `len`.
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

/// Loads DPO preference JSONL (`{"prompt": "...", "chosen": "...", "rejected": "..."}`).
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed JSONL or empty dataset.
pub fn load_dpo_jsonl(
    path: &Path,
    tokenizer: &Tokenizer,
    eos_token_id: Option<u32>,
    max_seq_len: usize,
) -> Result<Vec<DpoExample>> {
    let text = read_bounded_jsonl(path)?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: RawDpoRow = serde_json::from_str(trimmed)
            .map_err(|e| LmTrainError::InvalidInput(format!("DPO JSONL line {}: {e}", idx + 1)))?;
        let p_ids = encode_text(tokenizer, &row.prompt, true)?;
        let mut c_ids = encode_text(tokenizer, &row.chosen, false)?;
        let mut r_ids = encode_text(tokenizer, &row.rejected, false)?;
        if let Some(eos) = eos_token_id {
            if c_ids.last().copied() != Some(eos) {
                c_ids.push(eos);
            }
            if r_ids.last().copied() != Some(eos) {
                r_ids.push(eos);
            }
        }
        let chosen = CausalExample::from_prompt_completion(&p_ids, &c_ids, max_seq_len)?;
        let rejected = CausalExample::from_prompt_completion(&p_ids, &r_ids, max_seq_len)?;
        out.push(DpoExample { chosen, rejected });
    }
    if out.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "DPO dataset `{}` yielded zero valid examples",
            path.display()
        )));
    }
    Ok(out)
}

/// Loads GRPO / RLOO prompt-verifier JSONL (`{"prompt": "...", "answer": "..."}`).
///
/// # Errors
///
/// Returns [`LmTrainError`] on malformed JSONL or empty dataset.
pub fn load_grpo_jsonl(
    path: &Path,
    tokenizer: &Tokenizer,
    max_prompt_len: usize,
) -> Result<Vec<GrpoPromptExample>> {
    let text = read_bounded_jsonl(path)?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: RawGrpoRow = serde_json::from_str(trimmed)
            .map_err(|e| LmTrainError::InvalidInput(format!("GRPO JSONL line {}: {e}", idx + 1)))?;
        let mut prompt_ids = encode_text(tokenizer, &row.prompt, true)?;
        if max_prompt_len > 0 && prompt_ids.len() > max_prompt_len {
            prompt_ids.truncate(max_prompt_len);
        }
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
}
