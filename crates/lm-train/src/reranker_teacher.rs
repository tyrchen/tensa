//! Generic Causal-LM teacher log-probability scoring for [`RerankerGroupRecord`] datasets.
//!
//! Scores every `(context, candidate)` pair in a listwise reranker dataset with any supported
//! pretrained Causal LM (`Qwen3`, `Llama`, `Mistral`, `Gemma`, ...) via packed varlen
//! [`CausalLoraTrainer::forward_logprobs_batch`] (`apply_lora = false`) and `1.00 MiB` Apple CCE,
//! populating `teacher_scores` for soft-label KL distillation without allocating full `[B, S, V]`
//! logit tensors.
#![forbid(unsafe_code)]

use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};

use tensa_ops::TrainBackend;
use tokenizers::Tokenizer;

use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::{CausalLoraConfig, CausalLoraTrainer, LoraTarget},
    model::{BaseQuantMode, CausalLmModel},
    reranker::RerankerGroupRecord,
};

/// Configuration for Causal-LM teacher scoring of listwise reranker candidate groups.
#[derive(Debug, Clone, Copy)]
pub struct TeacherScoreConfig {
    /// Maximum candidate sequences packed into a single GPU forward batch.
    pub batch_size: usize,
    /// Maximum total tokens packed into a single GPU forward batch.
    pub max_batch_tokens: usize,
    /// Maximum trailing context tokens kept before each candidate span.
    pub max_context_tokens: usize,
    /// Maximum sequence length (`BOS + context + candidate`) passed to the teacher LM.
    pub max_seq_len: usize,
    /// Lower clamp bound on relative per-group teacher scores (`max(clamp_min, s - max_s)`).
    pub clamp_min: f32,
    /// Optional interpolation weight with relative `base_scores` (`0.0` = pure teacher LM,
    /// `0.35` = `0.35 * base_rel + 0.65 * teacher_rel`).
    pub base_blend: f32,
}

impl Default for TeacherScoreConfig {
    fn default() -> Self {
        Self {
            batch_size: 32,
            max_batch_tokens: 2048,
            max_context_tokens: 48,
            max_seq_len: 128,
            clamp_min: -12.0,
            base_blend: 0.0,
        }
    }
}

/// Normalizes raw candidate log-probabilities into relative scores clamped to `[clamp_min, 0.0]`
/// and optionally blends them with clamped relative `base_scores`.
#[must_use]
pub fn normalize_and_blend_teacher_scores(
    raw_teacher_lps: &[f32],
    base_scores: Option<&[f32]>,
    clamp_min: f32,
    base_blend: f32,
) -> Vec<f32> {
    if raw_teacher_lps.is_empty() {
        return Vec::new();
    }
    let max_t = raw_teacher_lps
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let t_rel: Vec<f32> = raw_teacher_lps
        .iter()
        .map(|&v| {
            let r = v - max_t;
            if r.is_finite() {
                r.clamp(clamp_min, 0.0)
            } else {
                clamp_min
            }
        })
        .collect();

    let alpha = base_blend.clamp(0.0, 1.0);
    if alpha > 0.0
        && let Some(bs) = base_scores
        && bs.len() == t_rel.len()
    {
        let max_b = bs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        return t_rel
            .iter()
            .zip(bs.iter())
            .map(|(&tr, &b)| {
                let br = (b - max_b).clamp(clamp_min, 0.0);
                alpha * br + (1.0 - alpha) * tr
            })
            .collect();
    }
    t_rel
}

fn build_teacher_example(
    tokenizer: &Tokenizer,
    bos_id: u32,
    vocab_size: usize,
    context: &str,
    candidate: &str,
    max_context_tokens: usize,
    max_seq_len: usize,
) -> Result<CausalExample> {
    let v = vocab_size.max(2) as u32;
    let mut prompt_ids = Vec::with_capacity(max_context_tokens + 1);
    prompt_ids.push(bos_id % v);
    if !context.is_empty()
        && let Ok(enc) = tokenizer.encode(context, false)
    {
        let ids = enc.get_ids();
        let start = ids.len().saturating_sub(max_context_tokens);
        prompt_ids.extend(ids[start..].iter().map(|&id| id % v));
    }

    let mut cand_ids: Vec<u32> = tokenizer
        .encode(candidate, false)
        .map(|enc| enc.get_ids().iter().map(|&id| id % v).collect())
        .unwrap_or_default();
    if cand_ids.is_empty() {
        cand_ids.push(bos_id % v);
    }

    CausalExample::from_prompt_completion(&prompt_ids, &cand_ids, max_seq_len.max(4))
}

/// Scores every record in `records` that is missing `teacher_scores` using a frozen Causal LM
/// loaded from `teacher_dir` (`quant_mode`), populating `rec.teacher_scores` in place.
///
/// Returns the number of candidate groups newly scored.
///
/// # Errors
/// Returns [`LmTrainError`] on model load, tokenizer, or GPU execution failures.
#[allow(clippy::disallowed_methods, clippy::cast_precision_loss)]
pub fn score_reranker_records_with_teacher<B: TrainBackend>(
    backend: Arc<B>,
    teacher_dir: &Path,
    quant_mode: BaseQuantMode,
    records: &mut [RerankerGroupRecord],
    cfg: &TeacherScoreConfig,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<usize> {
    let pending_groups: Vec<usize> = records
        .iter()
        .enumerate()
        .filter_map(|(gi, r)| {
            let needs = r
                .teacher_scores
                .as_ref()
                .is_none_or(|ts| ts.len() != r.candidates.len());
            needs.then_some(gi)
        })
        .collect();
    if pending_groups.is_empty() {
        return Ok(0);
    }

    let tok_path = teacher_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
        LmTrainError::InvalidInput(format!(
            "teacher tokenizer `{}` load failed: {e}",
            tok_path.display()
        ))
    })?;

    let model = Arc::new(CausalLmModel::load_with_quant(
        backend,
        teacher_dir,
        quant_mode,
    )?);
    let bos_id = model
        .config
        .bos_token_id
        .or_else(|| model.config.eos_token_ids.first().copied())
        .unwrap_or(1);
    let vocab_size = model.config.vocab_size;

    let mut scorer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 1,
            alpha: 1.0,
            targets: vec![LoraTarget::QProj],
            ..CausalLoraConfig::default()
        },
    )?;

    let mut flat_items: Vec<(usize, usize, CausalExample)> = Vec::new();
    let mut raw_scores: Vec<Vec<f32>> = vec![Vec::new(); records.len()];
    for &gi in &pending_groups {
        let k = records[gi].candidates.len();
        raw_scores[gi] = vec![cfg.clamp_min; k];
        for (ci, cand) in records[gi].candidates.iter().enumerate() {
            let ex = build_teacher_example(
                &tokenizer,
                bos_id,
                vocab_size,
                &records[gi].context,
                cand,
                cfg.max_context_tokens,
                cfg.max_seq_len,
            )?;
            flat_items.push((gi, ci, ex));
        }
    }

    let total_cands = flat_items.len();
    let max_bs = cfg.batch_size.max(1);
    let max_toks = cfg.max_batch_tokens.max(cfg.max_seq_len);
    let mut idx = 0_usize;
    let mut scored_cands = 0_usize;

    while idx < total_cands {
        let start = idx;
        let mut tok_sum = 0_usize;
        while idx < total_cands && (idx - start) < max_bs {
            let sl = flat_items[idx].2.seq_len();
            if idx > start && tok_sum + sl > max_toks {
                break;
            }
            tok_sum += sl;
            idx += 1;
        }
        let slice = &flat_items[start..idx];
        let refs: Vec<&CausalExample> = slice.iter().map(|(_, _, ex)| ex).collect();
        let outs = scorer.forward_logprobs_batch(&refs, false)?;
        for ((gi, ci, _), out) in slice.iter().zip(outs.iter()) {
            let lp_sum = -(out.mean_nll * (out.supervised_tokens as f64)) as f32;
            if let Some(slot) = raw_scores.get_mut(*gi).and_then(|v| v.get_mut(*ci)) {
                *slot = if lp_sum.is_finite() {
                    lp_sum
                } else {
                    cfg.clamp_min
                };
            }
        }
        scored_cands += slice.len();
        on_progress(scored_cands, total_cands);
    }

    for &gi in &pending_groups {
        let norm = normalize_and_blend_teacher_scores(
            &raw_scores[gi],
            records[gi].base_scores.as_deref(),
            cfg.clamp_min,
            cfg.base_blend,
        );
        records[gi].teacher_scores = Some(norm);
    }

    Ok(pending_groups.len())
}

/// Atomically writes [`RerankerGroupRecord`] rows as newline-delimited JSONL.
///
/// # Errors
/// Propagates filesystem or serialization errors.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn save_reranker_records_jsonl(path: &Path, records: &[RerankerGroupRecord]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("jsonl.tmp");
    {
        let file = File::create(&tmp)?;
        let mut w = BufWriter::new(file);
        for rec in records {
            serde_json::to_writer(&mut w, rec)?;
            writeln!(w)?;
        }
        w.flush()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::reranker::load_reranker_records_jsonl;

    #[test]
    fn test_should_normalize_and_blend_teacher_scores_cleanly() {
        let pure = normalize_and_blend_teacher_scores(&[-10.0, -12.0, -30.0], None, -12.0, 0.0);
        assert_eq!(pure, vec![0.0, -2.0, -12.0]);

        let blended = normalize_and_blend_teacher_scores(
            &[-10.0, -12.0, -30.0],
            Some(&[-1.0, 0.0, -5.0]),
            -12.0,
            0.35,
        );
        assert!((blended[0] - (-0.35)).abs() < 1e-5);
        assert!((blended[1] - (-1.30)).abs() < 1e-5);
        assert!((blended[2] - (0.35 * -5.0 + 0.65 * -12.0)).abs() < 1e-5);
    }

    #[test]
    fn test_should_roundtrip_teacher_scored_records_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scored.jsonl");
        let recs = vec![RerankerGroupRecord {
            context: "ctx".to_owned(),
            query: "q".to_owned(),
            candidates: vec!["a".to_owned(), "b".to_owned()],
            gold_idx: 0,
            base_scores: Some(vec![0.0, -1.2]),
            teacher_scores: Some(vec![0.0, -3.5]),
        }];
        save_reranker_records_jsonl(&path, &recs).unwrap();
        let loaded = load_reranker_records_jsonl(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].teacher_scores, Some(vec![0.0, -3.5]));
    }
}
