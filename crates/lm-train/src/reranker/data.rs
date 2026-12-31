use std::path::Path;

use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use super::config::RerankerConfig;
use crate::error::{LmTrainError, Result};

const MAX_RERANKER_JSONL_BYTES: u64 = 128 * 1024 * 1024;
const CANDIDATE_MARKER_FALLBACK_ID: u32 = 1;

/// Raw JSONL record for listwise candidate reranker training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankerGroupRecord {
    /// Optional surrounding context preceding the query.
    #[serde(default)]
    pub context: String,
    /// Query / input prompt to score candidates against.
    #[serde(default)]
    pub query: String,
    /// Candidate strings to rank (`len >= 2`).
    pub candidates: Vec<String>,
    /// Index of the ground-truth best candidate (`0..candidates.len()`).
    pub gold_idx: usize,
    /// Optional upstream retrieval/model base scores (length == `candidates.len()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_scores: Option<Vec<f32>>,
    /// Optional teacher reranker logits for listwise KL distillation (length ==
    /// `candidates.len()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_scores: Option<Vec<f32>>,
}

impl RerankerGroupRecord {
    /// Validates candidate count, `gold_idx` bounds, and optional score vector lengths.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on any schema violation.
    pub fn validate(&self) -> Result<()> {
        if self.candidates.len() < 2 {
            return Err(LmTrainError::InvalidInput(format!(
                "reranker record requires at least 2 candidates, got {}",
                self.candidates.len()
            )));
        }
        if self.gold_idx >= self.candidates.len() {
            return Err(LmTrainError::InvalidInput(format!(
                "reranker gold_idx={} out of bounds for {} candidates",
                self.gold_idx,
                self.candidates.len()
            )));
        }
        if let Some(ref bs) = self.base_scores
            && (bs.len() != self.candidates.len() || bs.iter().any(|v| !v.is_finite()))
        {
            return Err(LmTrainError::InvalidInput(
                "reranker base_scores must match candidates length and be finite".to_owned(),
            ));
        }
        if let Some(ref ts) = self.teacher_scores
            && (ts.len() != self.candidates.len() || ts.iter().any(|v| !v.is_finite()))
        {
            return Err(LmTrainError::InvalidInput(
                "reranker teacher_scores must match candidates length and be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Tokenized packed bidirectional candidate group with exact candidate-slot marker offsets.
#[derive(Debug, Clone)]
pub struct TokenizedRerankerGroup {
    /// Packed sequence token IDs `[S]`.
    pub token_ids: Vec<u32>,
    /// Exact token position (`0..S`) of each candidate's marker slot `[K]`.
    pub slot_positions: Vec<usize>,
    /// Ground-truth candidate index (`0..K`).
    pub gold_idx: usize,
    /// Optional base scores `[K]`.
    pub base_scores: Option<Vec<f32>>,
    /// Optional teacher logits `[K]`.
    pub teacher_scores: Option<Vec<f32>>,
}

/// Loads raw [`RerankerGroupRecord`] rows from a JSONL file.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on oversized, empty, or malformed JSONL.
#[allow(clippy::disallowed_methods)]
pub fn load_reranker_records_jsonl(path: &Path) -> Result<Vec<RerankerGroupRecord>> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_RERANKER_JSONL_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "reranker JSONL `{}` exceeds {MAX_RERANKER_JSONL_BYTES} bytes",
            path.display()
        )));
    }
    let raw = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: RerankerGroupRecord = serde_json::from_str(trimmed).map_err(|e| {
            LmTrainError::InvalidInput(format!(
                "invalid reranker JSONL at `{}` line {}: {e}",
                path.display(),
                idx + 1
            ))
        })?;
        rec.validate().map_err(|e| {
            LmTrainError::InvalidInput(format!(
                "invalid reranker record at `{}` line {}: {e}",
                path.display(),
                idx + 1
            ))
        })?;
        rows.push(rec);
    }
    if rows.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "reranker JSONL `{}` contains 0 rows",
            path.display()
        )));
    }
    Ok(rows)
}

fn encode_piece(text: &str, tokenizer: Option<&Tokenizer>, vocab_size: usize) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let v = vocab_size.max(2) as u32;
    if let Some(tok) = tokenizer
        && let Ok(enc) = tok.encode(text, false)
    {
        return enc.get_ids().iter().map(|&id| id % v).collect();
    }
    text.bytes().map(|b| (u32::from(b) % (v - 1)) + 1).collect()
}

/// Packs a [`RerankerGroupRecord`] into a single bidirectional sequence with explicit
/// candidate-slot marker positions, respecting `max_seq_len` while guaranteeing every candidate
/// receives an in-bounds marker slot.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] if `rec` is invalid or `max_seq_len < candidates.len()`.
pub fn tokenize_reranker_group(
    rec: &RerankerGroupRecord,
    tokenizer: Option<&Tokenizer>,
    vocab_size: usize,
    max_seq_len: usize,
    marker_token_id: Option<u32>,
) -> Result<TokenizedRerankerGroup> {
    rec.validate()?;
    let k = rec.candidates.len();
    if max_seq_len < k {
        return Err(LmTrainError::InvalidInput(format!(
            "max_seq_len ({max_seq_len}) must be >= number of candidates ({k})"
        )));
    }
    let marker = marker_token_id
        .unwrap_or(CANDIDATE_MARKER_FALLBACK_ID)
        .min((vocab_size.max(2) - 1) as u32);

    let mut prefix = Vec::new();
    if !rec.context.is_empty() {
        prefix.extend(encode_piece(&rec.context, tokenizer, vocab_size));
        prefix.push(marker);
    }
    if !rec.query.is_empty() {
        prefix.extend(encode_piece(&rec.query, tokenizer, vocab_size));
    }
    let cand_toks: Vec<Vec<u32>> = rec
        .candidates
        .iter()
        .map(|c| encode_piece(c, tokenizer, vocab_size))
        .collect();

    // Reserve at least 1 marker token per candidate; budget remaining tokens across prefix and
    // candidates cleanly.
    let reserve_for_cands = k.saturating_mul(2).min(max_seq_len);
    let max_prefix = max_seq_len.saturating_sub(reserve_for_cands);
    if prefix.len() > max_prefix {
        prefix.truncate(max_prefix);
    }

    let mut token_ids = prefix;
    let remaining_total = max_seq_len.saturating_sub(token_ids.len());
    let per_cand_budget = (remaining_total / k).max(1);
    let mut slot_positions = Vec::with_capacity(k);

    for (idx, c_ids) in cand_toks.iter().enumerate() {
        let remaining_cands = k - idx;
        let avail = max_seq_len.saturating_sub(token_ids.len());
        if avail < remaining_cands {
            // Should not occur because max_seq_len >= k, but guard defensively.
            slot_positions.push(token_ids.len().saturating_sub(1));
            continue;
        }
        let slot_pos = token_ids.len();
        slot_positions.push(slot_pos);
        token_ids.push(marker);
        let max_body =
            (per_cand_budget.saturating_sub(1)).min(avail.saturating_sub(remaining_cands));
        let take = c_ids.len().min(max_body);
        token_ids.extend_from_slice(&c_ids[..take]);
    }

    Ok(TokenizedRerankerGroup {
        token_ids,
        slot_positions,
        gold_idx: rec.gold_idx,
        base_scores: rec.base_scores.clone(),
        teacher_scores: rec.teacher_scores.clone(),
    })
}

/// Loads and tokenizes a reranker JSONL dataset.
///
/// # Errors
/// Propagates file or validation errors.
pub fn load_reranker_jsonl(
    path: &Path,
    tokenizer: Option<&Tokenizer>,
    cfg: &RerankerConfig,
) -> Result<Vec<TokenizedRerankerGroup>> {
    let recs = load_reranker_records_jsonl(path)?;
    recs.iter()
        .map(|r| {
            tokenize_reranker_group(
                r,
                tokenizer,
                cfg.vocab_size,
                cfg.max_seq_len,
                cfg.candidate_marker_token_id,
            )
        })
        .collect()
}

/// Loads and tokenizes a reranker JSONL dataset using `model_dir/tokenizer.json` when present.
///
/// # Errors
/// Propagates file or validation errors.
#[allow(clippy::disallowed_methods)]
pub fn load_reranker_jsonl_with_model_dir(
    path: &Path,
    model_dir: Option<&Path>,
    cfg: &RerankerConfig,
) -> Result<Vec<TokenizedRerankerGroup>> {
    let tokenizer = model_dir.and_then(|d| {
        let p = d.join("tokenizer.json");
        p.is_file().then(|| Tokenizer::from_file(&p).ok()).flatten()
    });
    load_reranker_jsonl(path, tokenizer.as_ref(), cfg)
}
