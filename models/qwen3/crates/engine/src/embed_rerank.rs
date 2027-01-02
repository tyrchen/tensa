//! `Qwen3-Embedding` & `Qwen3-Reranker` engines (`clade:RFC-176`, `clade:DES-603`) over
//! [`CausalQwen3`] and [`BidirQwen3`].

use std::cmp::Ordering;

use tensa_core::{Backend, BackendError};

use crate::{
    bidir::BidirQwen3,
    causal::CausalQwen3,
    error::{Qwen3Error, Result},
    weights::Qwen3Config,
};

/// Default task instruction used by `Qwen3-Reranker` when omitted.
pub const DEFAULT_RERANK_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

/// Assistant turn suffix appended after the document in `Qwen3-Reranker` prompts.
pub const QWEN3_RERANK_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn invalid_arg(kernel: &'static str, reason: impl Into<String>) -> Qwen3Error {
    BackendError::InvalidArgs {
        kernel,
        reason: reason.into(),
    }
    .into()
}

/// Sequence pooling strategy applied to post-`final_norm` hidden states `[seq_len, hidden_size]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Qwen3Pooling {
    /// Pool the final token representation (default for `Qwen3-Embedding`).
    #[default]
    LastToken,
    /// Arithmetic mean across all tokens in the sequence.
    Mean,
    /// Pool the first token (`index 0`, CLS / BOS position).
    Cls,
}

/// Configuration controlling pooling, Matryoshka truncation, normalization, and instruction
/// metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3EmbedOptions {
    /// Sequence pooling strategy (`LastToken`, `Mean`, or `Cls`).
    pub pooling: Qwen3Pooling,
    /// Optional Matryoshka (MRL) output dimension truncation (`1..=hidden_size`).
    pub dimensions: Option<usize>,
    /// Whether to apply L2 normalization after optional truncation.
    pub normalize: bool,
    /// Optional task instruction string.
    pub instruction: Option<String>,
}

impl Default for Qwen3EmbedOptions {
    fn default() -> Self {
        Self {
            pooling: Qwen3Pooling::LastToken,
            dimensions: None,
            normalize: true,
            instruction: None,
        }
    }
}

/// Formats an instruction-aware query per `Qwen3-Embedding` spec.
#[must_use]
pub fn format_qwen3_embed_instruction(instruction: &str, query: &str) -> String {
    format!("Instruct: {instruction}\nQuery:{query}")
}

/// Formats the shared `Qwen3-Reranker` prompt prefix up to `<Document>: `.
#[must_use]
pub fn format_qwen3_rerank_prefix(instruction: Option<&str>, query: &str) -> String {
    let inst = instruction
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_RERANK_INSTRUCTION);
    format!(
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query \
         and the Instruct provided. Note that the answer can only be \"yes\" or \
         \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: {inst}\n<Query>: {query}\n<Document>: "
    )
}

/// Formats a full query-document pair using the `Qwen3-Reranker` chat template.
#[must_use]
pub fn format_qwen3_rerank_prompt(
    instruction: Option<&str>,
    query: &str,
    document: &str,
) -> String {
    format!(
        "{}{document}{QWEN3_RERANK_SUFFIX}",
        format_qwen3_rerank_prefix(instruction, query)
    )
}

/// Pools row-major hidden states `[seq_len, hidden_size]` into a single `[hidden_size]` vector.
///
/// # Errors
/// Returns [`Qwen3Error`] on invalid shape or length mismatch.
pub fn pool_hidden_states(
    hidden: &[f32],
    seq_len: usize,
    hidden_size: usize,
    pooling: Qwen3Pooling,
) -> Result<Vec<f32>> {
    const K: &str = "pool_hidden_states";
    let expected = seq_len
        .checked_mul(hidden_size)
        .filter(|&n| n > 0 && hidden.len() == n)
        .ok_or_else(|| {
            invalid_arg(
                K,
                format!(
                    "invalid hidden len {} for [{seq_len}, {hidden_size}]",
                    hidden.len()
                ),
            )
        })?;
    match pooling {
        Qwen3Pooling::Cls => Ok(hidden[..hidden_size].to_vec()),
        Qwen3Pooling::LastToken => Ok(hidden[expected - hidden_size..expected].to_vec()),
        Qwen3Pooling::Mean => {
            let mut accum = vec![0.0_f64; hidden_size];
            for row in hidden.chunks_exact(hidden_size) {
                for (dst, &val) in accum.iter_mut().zip(row) {
                    *dst += f64::from(val);
                }
            }
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            Ok(accum
                .into_iter()
                .map(|s| (s / (seq_len as f64)) as f32)
                .collect())
        }
    }
}

/// Applies optional Matryoshka truncation followed by zero-vector-safe L2 normalization.
///
/// # Errors
/// Returns [`Qwen3Error`] if `vec` is empty, `dimensions` is out of range, or values are
/// non-finite.
pub fn postprocess_embedding(
    vec: &mut Vec<f32>,
    dimensions: Option<usize>,
    normalize: bool,
) -> Result<()> {
    const K: &str = "postprocess_embedding";
    if vec.is_empty() {
        return Err(invalid_arg(K, "embedding vector must not be empty"));
    }
    if let Some(dims) = dimensions {
        if dims == 0 || dims > vec.len() {
            return Err(invalid_arg(
                K,
                format!("dimensions ({dims}) out of 1..={}", vec.len()),
            ));
        }
        vec.truncate(dims);
    }
    if normalize {
        if vec.iter().any(|v| !v.is_finite()) {
            return Err(invalid_arg(K, "embedding contains non-finite values"));
        }
        let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if norm_sq > 0.0 {
            let inv = 1.0_f64 / norm_sq.sqrt();
            #[allow(clippy::cast_possible_truncation)]
            for v in vec.iter_mut() {
                *v = (f64::from(*v) * inv) as f32;
            }
        }
    }
    Ok(())
}

/// Computes overflow- and NaN-safe `softmax([no_logit, yes_logit])[1]` in `[0.0, 1.0]`.
#[must_use]
pub fn yes_no_log_odds_score(yes_logit: f32, no_logit: f32) -> f32 {
    if yes_logit.is_nan() || no_logit.is_nan() {
        return 0.0;
    }
    if yes_logit.is_infinite() && no_logit.is_infinite() {
        return if yes_logit.is_sign_positive() == no_logit.is_sign_positive() {
            0.5
        } else if yes_logit.is_sign_positive() {
            1.0
        } else {
            0.0
        };
    }
    if yes_logit == f32::INFINITY || no_logit == f32::NEG_INFINITY {
        return 1.0;
    }
    if yes_logit == f32::NEG_INFINITY || no_logit == f32::INFINITY {
        return 0.0;
    }
    stable_sigmoid_f64(f64::from(yes_logit) - f64::from(no_logit))
}

#[inline]
fn stable_sigmoid_f64(x: f64) -> f32 {
    if x.is_nan() {
        return 0.0;
    }
    let p = if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    };
    #[allow(clippy::cast_possible_truncation)]
    let out = (p as f32).clamp(0.0, 1.0);
    out
}

/// One ranked document hit produced by [`rank_scores`] or [`Qwen3Reranker::rerank_tokenized`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankHit {
    /// Zero-based index of the document in the input slice.
    pub index: usize,
    /// Relevance score (higher is more relevant).
    pub relevance_score: f32,
}

/// Sorts `scores` descending with lowest-index tie-breaks, NaN-last ordering, and optional `top_n`.
#[must_use]
pub fn rank_scores(scores: &[f32], top_n: Option<usize>) -> Vec<RerankHit> {
    let mut hits: Vec<RerankHit> = scores
        .iter()
        .enumerate()
        .map(|(index, &relevance_score)| RerankHit {
            index,
            relevance_score,
        })
        .collect();
    hits.sort_by(|a, b| {
        match (a.relevance_score.is_nan(), b.relevance_score.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => b
                .relevance_score
                .partial_cmp(&a.relevance_score)
                .unwrap_or(Ordering::Equal),
        }
        .then_with(|| a.index.cmp(&b.index))
    });
    if let Some(limit) = top_n {
        hits.truncate(limit);
    }
    hits
}

/// Underlying Qwen3 Transformer backbone used by [`Qwen3Embedder`].
#[derive(Debug)]
pub enum Qwen3EmbedBackbone<B: Backend> {
    /// Causal Qwen3 backbone (`Qwen3-Embedding`).
    Causal(CausalQwen3<B>),
    /// Unmasked bidirectional Qwen3 encoder backbone.
    Bidir(BidirQwen3<B>),
}

/// Backend-generic `Qwen3-Embedding` dense vector engine.
#[derive(Debug)]
pub struct Qwen3Embedder<B: Backend> {
    backbone: Qwen3EmbedBackbone<B>,
}

impl<B: Backend> Qwen3Embedder<B> {
    /// Wraps an already-loaded [`Qwen3EmbedBackbone`].
    #[must_use]
    pub const fn new(backbone: Qwen3EmbedBackbone<B>) -> Self {
        Self { backbone }
    }
    /// Creates an embedder backed by a causal Qwen3 checkpoint.
    #[must_use]
    pub const fn from_causal(model: CausalQwen3<B>) -> Self {
        Self::new(Qwen3EmbedBackbone::Causal(model))
    }
    /// Creates an embedder backed by a bidirectional Qwen3 encoder checkpoint.
    #[must_use]
    pub const fn from_bidir(model: BidirQwen3<B>) -> Self {
        Self::new(Qwen3EmbedBackbone::Bidir(model))
    }
    /// Returns parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        match &self.backbone {
            Qwen3EmbedBackbone::Causal(m) => m.config(),
            Qwen3EmbedBackbone::Bidir(m) => m.config(),
        }
    }
    /// Returns total device/host weight footprint in bytes.
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        match &self.backbone {
            Qwen3EmbedBackbone::Causal(m) => m.weight_bytes(),
            Qwen3EmbedBackbone::Bidir(m) => m.weight_bytes(),
        }
    }
    /// Releases working memory while idle.
    pub fn trim_memory(&mut self) {
        match &mut self.backbone {
            Qwen3EmbedBackbone::Causal(m) => m.trim_memory(),
            Qwen3EmbedBackbone::Bidir(m) => m.trim_memory(),
        }
    }
    /// Borrows the underlying [`Qwen3EmbedBackbone`].
    #[must_use]
    pub const fn backbone(&self) -> &Qwen3EmbedBackbone<B> {
        &self.backbone
    }
    /// Mutably borrows the underlying [`Qwen3EmbedBackbone`].
    #[must_use]
    pub const fn backbone_mut(&mut self) -> &mut Qwen3EmbedBackbone<B> {
        &mut self.backbone
    }

    /// Encodes one tokenized sequence into a pooled, postprocessed embedding vector.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] on empty input, invalid options, or execution failure.
    pub fn embed_tokens(
        &mut self,
        token_ids: &[u32],
        opts: &Qwen3EmbedOptions,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(invalid_arg(
                "Qwen3Embedder::embed_tokens",
                "empty token slice",
            ));
        }
        let h = self.config().hidden_size;
        let mut pooled = match &mut self.backbone {
            Qwen3EmbedBackbone::Causal(m) => match opts.pooling {
                Qwen3Pooling::LastToken => m.forward_last_hidden_f32(token_ids, 0)?,
                Qwen3Pooling::Cls => m.forward_last_hidden_f32(&token_ids[..1], 0)?,
                Qwen3Pooling::Mean => pool_hidden_states(
                    &m.forward_hidden_f32(token_ids, 0)?,
                    token_ids.len(),
                    h,
                    Qwen3Pooling::Mean,
                )?,
            },
            Qwen3EmbedBackbone::Bidir(m) => pool_hidden_states(
                &m.forward_hidden_f32(token_ids)?,
                token_ids.len(),
                h,
                opts.pooling,
            )?,
        };
        postprocess_embedding(&mut pooled, opts.dimensions, opts.normalize)?;
        Ok(pooled)
    }

    /// Encodes a batch of tokenized sequences using `opts`.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] if any item fails.
    pub fn embed_batch(
        &mut self,
        batch: &[&[u32]],
        opts: &Qwen3EmbedOptions,
    ) -> Result<Vec<Vec<f32>>> {
        batch.iter().map(|&t| self.embed_tokens(t, opts)).collect()
    }
}

#[derive(Debug)]
enum RerankScorer {
    YesNo { yes_token_id: u32, no_token_id: u32 },
    ScalarHead { weights: Vec<f32>, bias: f32 },
}

/// Backend-generic `Qwen3-Reranker` engine wrapping [`CausalQwen3`].
#[derive(Debug)]
pub struct Qwen3Reranker<B: Backend> {
    model: CausalQwen3<B>,
    scorer: RerankScorer,
}

impl<B: Backend> Qwen3Reranker<B> {
    /// Creates a `Qwen3-Reranker` using official `yes`/`no` log-odds scoring.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] if IDs are out of vocabulary bounds or identical.
    pub fn new(model: CausalQwen3<B>, yes_token_id: u32, no_token_id: u32) -> Result<Self> {
        let vocab = model.config().vocab_size;
        if (yes_token_id as usize) >= vocab
            || (no_token_id as usize) >= vocab
            || yes_token_id == no_token_id
        {
            return Err(invalid_arg(
                "Qwen3Reranker::new",
                format!("invalid yes/no IDs ({yes_token_id}/{no_token_id}) for vocab {vocab}"),
            ));
        }
        Ok(Self {
            model,
            scorer: RerankScorer::YesNo {
                yes_token_id,
                no_token_id,
            },
        })
    }

    /// Creates a reranker scoring the final hidden state via `sigmoid(dot(weights, h) + bias)`.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] if `weights.len() != hidden_size`.
    pub fn with_scalar_head(model: CausalQwen3<B>, weights: Vec<f32>, bias: f32) -> Result<Self> {
        if weights.len() != model.config().hidden_size {
            return Err(invalid_arg(
                "Qwen3Reranker::with_scalar_head",
                "scalar head len mismatch",
            ));
        }
        Ok(Self {
            model,
            scorer: RerankScorer::ScalarHead { weights, bias },
        })
    }

    /// Returns parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        self.model.config()
    }
    /// Returns total device/host weight footprint in bytes.
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.model.weight_bytes()
    }
    /// Returns maximum supported sequence length (KV slots).
    #[must_use]
    pub const fn max_kv_slots(&self) -> usize {
        self.model.max_kv_slots()
    }
    /// Returns the configured `yes` token ID when using `yes`/`no` scoring.
    #[must_use]
    pub const fn yes_token_id(&self) -> Option<u32> {
        match self.scorer {
            RerankScorer::YesNo { yes_token_id, .. } => Some(yes_token_id),
            RerankScorer::ScalarHead { .. } => None,
        }
    }
    /// Returns the configured `no` token ID when using `yes`/`no` scoring.
    #[must_use]
    pub const fn no_token_id(&self) -> Option<u32> {
        match self.scorer {
            RerankScorer::YesNo { no_token_id, .. } => Some(no_token_id),
            RerankScorer::ScalarHead { .. } => None,
        }
    }
    /// Releases working memory while idle.
    pub fn trim_memory(&mut self) {
        self.model.trim_memory();
    }
    /// Borrows the underlying [`CausalQwen3`] engine.
    #[must_use]
    pub const fn model(&self) -> &CausalQwen3<B> {
        &self.model
    }
    /// Mutably borrows the underlying [`CausalQwen3`] engine.
    #[must_use]
    pub const fn model_mut(&mut self) -> &mut CausalQwen3<B> {
        &mut self.model
    }

    /// Scores one tokenized query-document prompt with automatic KV prefix reuse.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] on empty/overflowing input or execution failure.
    pub fn score_pair_tokens(&mut self, token_ids: &[u32]) -> Result<f32> {
        const K: &str = "Qwen3Reranker::score_pair_tokens";
        if token_ids.is_empty() {
            return Err(invalid_arg(K, "empty token slice"));
        }
        let lcp = self.model.checkout_prefix_lcp(token_ids, 1);
        let tail = token_ids
            .get(lcp..)
            .ok_or_else(|| invalid_arg(K, "prefix split out of bounds"))?;
        match &self.scorer {
            RerankScorer::YesNo {
                yes_token_id,
                no_token_id,
            } => {
                let logits = self.model.forward_last_logits(tail, lcp)?;
                self.model.save_prefix(token_ids, token_ids.len());
                let yes = *logits
                    .get(*yes_token_id as usize)
                    .ok_or_else(|| invalid_arg(K, "yes OOB"))?;
                let no = *logits
                    .get(*no_token_id as usize)
                    .ok_or_else(|| invalid_arg(K, "no OOB"))?;
                Ok(yes_no_log_odds_score(yes, no))
            }
            RerankScorer::ScalarHead { weights, bias } => {
                let hidden = self.model.forward_last_hidden_f32(tail, lcp)?;
                self.model.save_prefix(token_ids, token_ids.len());
                let dot: f64 = f64::from(*bias)
                    + weights
                        .iter()
                        .zip(&hidden)
                        .map(|(&w, &h)| f64::from(w) * f64::from(h))
                        .sum::<f64>();
                Ok(stable_sigmoid_f64(dot))
            }
        }
    }

    /// Scores every tokenized prompt in `pairs` and returns sorted [`RerankHit`]s.
    ///
    /// # Errors
    /// Returns [`Qwen3Error`] if any pair fails.
    pub fn rerank_tokenized(
        &mut self,
        pairs: &[&[u32]],
        top_n: Option<usize>,
    ) -> Result<Vec<RerankHit>> {
        let scores: Result<Vec<f32>> = pairs.iter().map(|&p| self.score_pair_tokens(p)).collect();
        Ok(rank_scores(&scores?, top_n))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn test_should_format_embed_instruction_and_rerank_prompt_per_qwen3_spec() {
        assert_eq!(
            format_qwen3_embed_instruction("Retrieve relevant docs", "rust async runtime"),
            "Instruct: Retrieve relevant docs\nQuery:rust async runtime"
        );
        let default_prompt =
            format_qwen3_rerank_prompt(None, "What is Rust?", "A systems language.");
        let expected_default = format!(
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the \
             Query and the Instruct provided. Note that the answer can only be \"yes\" or \
             \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: \
             {DEFAULT_RERANK_INSTRUCTION}\n<Query>: What is Rust?\n<Document>: A systems \
             language.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(default_prompt, expected_default);
        assert_eq!(
            format_qwen3_rerank_prompt(Some("   "), "What is Rust?", "A systems language."),
            expected_default
        );
        let custom =
            format_qwen3_rerank_prompt(Some("Match code snippets"), "sort vec", "v.sort()");
        assert!(
            custom.contains(
                "<Instruct>: Match code snippets\n<Query>: sort vec\n<Document>: v.sort()"
            )
        );
        assert!(custom.ends_with(QWEN3_RERANK_SUFFIX));
    }

    #[test]
    fn test_should_pool_hidden_states_for_last_token_mean_and_cls() {
        let hidden = vec![
            1.0_f32, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0, 7.0, 8.0, 9.0, 10.0,
        ];
        assert_eq!(
            pool_hidden_states(&hidden, 3, 4, Qwen3Pooling::Cls).expect("cls"),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            pool_hidden_states(&hidden, 3, 4, Qwen3Pooling::LastToken).expect("last"),
            vec![7.0, 8.0, 9.0, 10.0]
        );
        assert_eq!(
            pool_hidden_states(&hidden, 3, 4, Qwen3Pooling::Mean).expect("mean"),
            vec![4.0, 5.0, 6.0, 7.0]
        );
        assert!(pool_hidden_states(&hidden, 0, 4, Qwen3Pooling::LastToken).is_err());
        assert!(pool_hidden_states(&hidden, 3, 0, Qwen3Pooling::LastToken).is_err());
        assert!(pool_hidden_states(&hidden, 2, 4, Qwen3Pooling::Mean).is_err());
    }

    #[test]
    fn test_should_postprocess_matryoshka_truncation_and_l2_norm_with_zero_guard() {
        let mut v = vec![3.0_f32, 4.0, 100.0, 200.0];
        postprocess_embedding(&mut v, Some(2), true).expect("truncate + norm");
        assert_eq!(v.len(), 2);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut raw = vec![3.0_f32, 4.0, 5.0];
        postprocess_embedding(&mut raw, Some(2), false).expect("truncate raw");
        assert_eq!(raw, vec![3.0, 4.0]);
        let mut zeros = vec![0.0_f32; 4];
        postprocess_embedding(&mut zeros, None, true).expect("zero guard");
        assert_eq!(zeros, vec![0.0; 4]);
        let mut bad = vec![1.0_f32, 2.0];
        assert!(postprocess_embedding(&mut bad, Some(0), true).is_err());
        assert!(postprocess_embedding(&mut bad, Some(3), true).is_err());
        assert!(postprocess_embedding(&mut Vec::new(), None, true).is_err());
        assert!(postprocess_embedding(&mut vec![1.0_f32, f32::NAN], None, true).is_err());
    }

    #[test]
    fn test_should_compute_numerically_stable_yes_no_log_odds_scores() {
        assert!((yes_no_log_odds_score(0.0, 0.0) - 0.5).abs() < 1e-6);
        assert!((yes_no_log_odds_score(1000.0, 1000.0) - 0.5).abs() < 1e-6);
        assert!((yes_no_log_odds_score(-1000.0, -1000.0) - 0.5).abs() < 1e-6);
        let expected = (1.0_f64 / (1.0 + (-1.0_f64).exp())) as f32;
        assert!((yes_no_log_odds_score(1000.0, 999.0) - expected).abs() < 1e-6);
        assert!((yes_no_log_odds_score(-999.0, -1000.0) - expected).abs() < 1e-6);
        assert_eq!(yes_no_log_odds_score(1000.0, -1000.0), 1.0);
        assert_eq!(yes_no_log_odds_score(-1000.0, 1000.0), 0.0);
        assert_eq!(yes_no_log_odds_score(f32::INFINITY, 0.0), 1.0);
        assert_eq!(yes_no_log_odds_score(0.0, f32::INFINITY), 0.0);
        assert_eq!(yes_no_log_odds_score(f32::INFINITY, f32::INFINITY), 0.5);
        assert_eq!(
            yes_no_log_odds_score(f32::NEG_INFINITY, f32::NEG_INFINITY),
            0.5
        );
        assert_eq!(yes_no_log_odds_score(f32::NAN, 1.0), 0.0);
        assert_eq!(yes_no_log_odds_score(1.0, f32::NAN), 0.0);
        assert_eq!(yes_no_log_odds_score(f32::NAN, f32::NAN), 0.0);
    }

    #[test]
    fn test_should_rank_scores_descending_with_deterministic_lowest_index_tie_break() {
        let scores = [0.5_f32, 0.9, 0.5, 0.9, 0.1, f32::NAN];
        let ranked = rank_scores(&scores, None);
        assert_eq!(
            ranked.iter().map(|h| h.index).collect::<Vec<_>>(),
            vec![1, 3, 0, 2, 4, 5]
        );
        assert_eq!(
            (ranked[0].relevance_score, ranked[1].relevance_score),
            (0.9, 0.9)
        );
        let top2 = rank_scores(&scores, Some(2));
        assert_eq!(top2.iter().map(|h| h.index).collect::<Vec<_>>(), vec![1, 3]);
        assert!(rank_scores(&scores, Some(0)).is_empty());
        let def = Qwen3EmbedOptions::default();
        assert_eq!(
            (def.pooling, def.normalize, def.dimensions, def.instruction),
            (Qwen3Pooling::LastToken, true, None, None)
        );
    }
}
