use serde::{Deserialize, Serialize};
use tensa_ops::CCE_IGNORE_INDEX;

use crate::error::{LmTrainError, Result};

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
pub(super) struct ShareGptTurn {
    pub(super) from: String,
    pub(super) value: String,
}

/// Flexible SFT JSONL row supporting OpenAI `messages`, ShareGPT `conversations`, Alpaca
/// `instruction/input/output`, `prompt/completion` (with `question/answer` & `user/assistant`
/// aliases), and plain `text` continuation rows.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(super) enum RawSftRow {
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
pub(super) enum DpoSide {
    Text(String),
    Messages(Vec<ChatMessage>),
}

#[derive(Debug, Deserialize)]
pub(super) struct RawDpoRow {
    #[serde(default)]
    pub(super) prompt: String,
    pub(super) chosen: DpoSide,
    pub(super) rejected: DpoSide,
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
pub(super) struct RawGrpoRow {
    #[serde(alias = "question")]
    pub(super) prompt: String,
    #[serde(default)]
    pub(super) answer: String,
}

/// Fast head-streaming preview summary returned by [`super::preview_dataset_samples`].
#[derive(Debug, Clone)]
pub struct DatasetSamplePreview {
    /// Total readable rows in the dataset (`O(1)` footer count for Parquet).
    pub total_rows: usize,
    /// Duplicate rows observed within the head preview window.
    pub duplicate_count: usize,
    /// Up to `max_samples` `(prompt, completion)` preview pairs.
    pub samples: Vec<(String, String)>,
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
