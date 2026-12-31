//! `Qwen3-Embedding` & `Qwen3-Reranker` inference engines (`clade:RFC-176`, `clade:DES-603`).
//!
//! Built directly on top of [`CausalQwen3`] and [`BidirQwen3`] with zero tokenizer coupling:
//! - [`Qwen3Embedder`]: dense vector extraction with [`Qwen3Pooling`] (`LastToken`, `Mean`, `Cls`),
//!   Matryoshka (MRL) dimension truncation, and zero-vector-safe L2 normalization.
//! - [`Qwen3Reranker`]: pairwise relevance scoring using either the official `Qwen3-Reranker`
//!   `yes`/`no` log-odds (`softmax([no_logit, yes_logit])[1]`) with automatic O(1) linear KV prefix
//!   reuse across documents, or a general scalar linear head over the final hidden state.

use std::cmp::Ordering;

use tensa_core::{Backend, BackendError};

use crate::{bidir::BidirQwen3, causal::CausalQwen3, error::Result, weights::Qwen3Config};

/// Official default task instruction used by `Qwen3-Reranker` checkpoints when the caller omits
/// an explicit instruction.
pub const DEFAULT_RERANK_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

/// Official assistant turn suffix appended after the document text in `Qwen3-Reranker` prompts.
pub const QWEN3_RERANK_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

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

/// Configuration controlling pooling, Matryoshka truncation, normalization, and optional task
/// instruction metadata for [`Qwen3Embedder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3EmbedOptions {
    /// Sequence pooling strategy (`LastToken`, `Mean`, or `Cls`).
    pub pooling: Qwen3Pooling,
    /// Optional Matryoshka (MRL) output dimension truncation (`1..=hidden_size`).
    pub dimensions: Option<usize>,
    /// Whether to apply L2 normalization after optional truncation.
    pub normalize: bool,
    /// Optional task instruction string (callers can format queries via
    /// [`format_qwen3_embed_instruction`]).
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

/// Formats an instruction-aware query using the official `Qwen3-Embedding` prompt convention.
#[must_use]
pub fn format_qwen3_embed_instruction(instruction: &str, query: &str) -> String {
    format!("Instruct: {instruction}\nQuery:{query}")
}

/// Formats the shared `Qwen3-Reranker` prompt prefix up to and including `<Document>: `.
///
/// Tokenizing this prefix once per query and appending `<document_tokens>` +
/// [`QWEN3_RERANK_SUFFIX`] guarantees that document truncation never clips the assistant `<think>`
/// suffix and maximizes linear KV prefix cache hits across documents.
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

/// Formats a full query-document pair using the official `Qwen3-Reranker` chat template.
#[must_use]
pub fn format_qwen3_rerank_prompt(
    instruction: Option<&str>,
    query: &str,
    document: &str,
) -> String {
    let mut prompt = format_qwen3_rerank_prefix(instruction, query);
    prompt.push_str(document);
    prompt.push_str(QWEN3_RERANK_SUFFIX);
    prompt
}

/// Pools row-major hidden states `[seq_len, hidden_size]` into a single `[hidden_size]` vector.
///
/// # Errors
///
/// Returns [`crate::Qwen3Error`] if `seq_len == 0`, `hidden_size == 0`, or
/// `hidden.len() != seq_len * hidden_size`.
pub fn pool_hidden_states(
    hidden: &[f32],
    seq_len: usize,
    hidden_size: usize,
    pooling: Qwen3Pooling,
) -> Result<Vec<f32>> {
    if seq_len == 0 || hidden_size == 0 {
        return Err(BackendError::InvalidArgs {
            kernel: "pool_hidden_states",
            reason: format!("seq_len ({seq_len}) and hidden_size ({hidden_size}) must be > 0"),
        }
        .into());
    }
    let expected = seq_len
        .checked_mul(hidden_size)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: "pool_hidden_states",
            reason: format!("seq_len ({seq_len}) * hidden_size ({hidden_size}) overflowed usize"),
        })?;
    if hidden.len() != expected {
        return Err(BackendError::InvalidArgs {
            kernel: "pool_hidden_states",
            reason: format!(
                "hidden length {} does not match seq_len ({seq_len}) * hidden_size \
                 ({hidden_size}) = {expected}",
                hidden.len()
            ),
        }
        .into());
    }

    match pooling {
        Qwen3Pooling::Cls => {
            let row = hidden
                .get(..hidden_size)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "pool_hidden_states",
                    reason: "CLS slice out of bounds".to_owned(),
                })?;
            Ok(row.to_vec())
        }
        Qwen3Pooling::LastToken => {
            let start = (seq_len - 1).checked_mul(hidden_size).ok_or_else(|| {
                BackendError::InvalidArgs {
                    kernel: "pool_hidden_states",
                    reason: "last-token row offset overflowed usize".to_owned(),
                }
            })?;
            let end = start
                .checked_add(hidden_size)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "pool_hidden_states",
                    reason: "last-token row end overflowed usize".to_owned(),
                })?;
            let row = hidden
                .get(start..end)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "pool_hidden_states",
                    reason: "last-token slice out of bounds".to_owned(),
                })?;
            Ok(row.to_vec())
        }
        Qwen3Pooling::Mean => {
            let mut accum = vec![0.0_f64; hidden_size];
            for row in hidden.chunks_exact(hidden_size) {
                for (dst, &val) in accum.iter_mut().zip(row.iter()) {
                    *dst += f64::from(val);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let inv_len = 1.0_f64 / (seq_len as f64);
            #[allow(clippy::cast_possible_truncation)]
            let out = accum.into_iter().map(|s| (s * inv_len) as f32).collect();
            Ok(out)
        }
    }
}

/// Applies optional Matryoshka dimension truncation followed by zero-vector-safe L2 normalization.
///
/// # Errors
///
/// Returns [`crate::Qwen3Error`] if `vec` is empty, `dimensions` is `Some(0)` or exceeds
/// `vec.len()`, or `vec` contains non-finite values when normalization is requested.
pub fn postprocess_embedding(
    vec: &mut Vec<f32>,
    dimensions: Option<usize>,
    normalize: bool,
) -> Result<()> {
    if vec.is_empty() {
        return Err(BackendError::InvalidArgs {
            kernel: "postprocess_embedding",
            reason: "embedding vector must not be empty".to_owned(),
        }
        .into());
    }
    if let Some(dims) = dimensions {
        if dims == 0 || dims > vec.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "postprocess_embedding",
                reason: format!(
                    "dimensions ({dims}) must be in 1..={} for this model",
                    vec.len()
                ),
            }
            .into());
        }
        vec.truncate(dims);
    }
    if normalize {
        let mut norm_sq = 0.0_f64;
        for &v in vec.iter() {
            if !v.is_finite() {
                return Err(BackendError::InvalidArgs {
                    kernel: "postprocess_embedding",
                    reason: "embedding contains non-finite values".to_owned(),
                }
                .into());
            }
            let d = f64::from(v);
            norm_sq += d * d;
        }
        if norm_sq > 0.0 {
            let inv_norm = 1.0_f64 / norm_sq.sqrt();
            for v in vec.iter_mut() {
                #[allow(clippy::cast_possible_truncation)]
                {
                    *v = (f64::from(*v) * inv_norm) as f32;
                }
            }
        }
    }
    Ok(())
}

/// Computes the numerically stable probability `softmax([no_logit, yes_logit])[1]` in `[0.0, 1.0]`.
///
/// Overflow-safe for extreme logits (e.g. `±1000` or `±inf`) and `NaN`-safe (returns `0.0` if
/// either logit is `NaN`).
#[must_use]
pub fn yes_no_log_odds_score(yes_logit: f32, no_logit: f32) -> f32 {
    if yes_logit.is_nan() || no_logit.is_nan() {
        return 0.0;
    }
    if yes_logit.is_infinite() && no_logit.is_infinite() {
        return match (yes_logit.is_sign_positive(), no_logit.is_sign_positive()) {
            (true, true) | (false, false) => 0.5,
            (true, false) => 1.0,
            (false, true) => 0.0,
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

fn cmp_score_desc(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.partial_cmp(&a).unwrap_or(Ordering::Equal),
    }
}

/// Sorts document `scores` in descending order with deterministic lowest-index tie-breaking and
/// optional `top_n` truncation. Any `NaN` scores are ordered last.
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
        cmp_score_desc(a.relevance_score, b.relevance_score).then_with(|| a.index.cmp(&b.index))
    });
    if let Some(limit) = top_n {
        hits.truncate(limit);
    }
    hits
}

/// Underlying Qwen3 Transformer backbone used by [`Qwen3Embedder`].
#[derive(Debug)]
pub enum Qwen3EmbedBackbone<B: Backend> {
    /// Causal Qwen3 backbone (standard for official `Qwen3-Embedding` checkpoints).
    Causal(CausalQwen3<B>),
    /// Unmasked bidirectional Qwen3 encoder backbone.
    Bidir(BidirQwen3<B>),
}

/// Backend-generic `Qwen3-Embedding` dense vector engine wrapping either [`CausalQwen3`] or
/// [`BidirQwen3`].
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

    /// Creates an embedder backed by a causal Qwen3 checkpoint (`Qwen3-Embedding`).
    #[must_use]
    pub const fn from_causal(model: CausalQwen3<B>) -> Self {
        Self {
            backbone: Qwen3EmbedBackbone::Causal(model),
        }
    }

    /// Creates an embedder backed by a bidirectional Qwen3 encoder checkpoint.
    #[must_use]
    pub const fn from_bidir(model: BidirQwen3<B>) -> Self {
        Self {
            backbone: Qwen3EmbedBackbone::Bidir(model),
        }
    }

    /// Returns parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        match &self.backbone {
            Qwen3EmbedBackbone::Causal(m) => m.config(),
            Qwen3EmbedBackbone::Bidir(m) => m.config(),
        }
    }

    /// Returns total packed weight arena size in bytes.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        match &self.backbone {
            Qwen3EmbedBackbone::Causal(m) => m.weight_bytes(),
            Qwen3EmbedBackbone::Bidir(m) => m.weight_bytes(),
        }
    }

    /// Releases device-private KV pool and scratchpad arena while idle.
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

    /// Encodes one tokenized sequence into a pooled, optionally Matryoshka-truncated and
    /// L2-normalized embedding vector.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if `token_ids` is empty, options are invalid, or GPU
    /// execution fails.
    pub fn embed_tokens(
        &mut self,
        token_ids: &[u32],
        opts: &Qwen3EmbedOptions,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Embedder::embed_tokens",
                reason: "empty token slice".to_owned(),
            }
            .into());
        }
        let hidden_size = self.config().hidden_size;
        let mut pooled = match &mut self.backbone {
            Qwen3EmbedBackbone::Causal(model) => match opts.pooling {
                Qwen3Pooling::LastToken => model.forward_last_hidden_f32(token_ids, 0)?,
                Qwen3Pooling::Cls => {
                    let first = token_ids
                        .get(..1)
                        .ok_or_else(|| BackendError::InvalidArgs {
                            kernel: "Qwen3Embedder::embed_tokens",
                            reason: "empty token slice".to_owned(),
                        })?;
                    model.forward_last_hidden_f32(first, 0)?
                }
                Qwen3Pooling::Mean => {
                    let hidden = model.forward_hidden_f32(token_ids, 0)?;
                    pool_hidden_states(&hidden, token_ids.len(), hidden_size, Qwen3Pooling::Mean)?
                }
            },
            Qwen3EmbedBackbone::Bidir(model) => {
                let hidden = model.forward_hidden_f32(token_ids)?;
                pool_hidden_states(&hidden, token_ids.len(), hidden_size, opts.pooling)?
            }
        };
        postprocess_embedding(&mut pooled, opts.dimensions, opts.normalize)?;
        Ok(pooled)
    }

    /// Encodes a batch of tokenized sequences using the same [`Qwen3EmbedOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if any item fails validation or GPU execution.
    pub fn embed_batch(
        &mut self,
        batch: &[&[u32]],
        opts: &Qwen3EmbedOptions,
    ) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(batch.len());
        for &tokens in batch {
            out.push(self.embed_tokens(tokens, opts)?);
        }
        Ok(out)
    }
}

#[derive(Debug)]
enum RerankScorer {
    YesNo { yes_token_id: u32, no_token_id: u32 },
    ScalarHead { weights: Vec<f32>, bias: f32 },
}

/// Backend-generic `Qwen3-Reranker` engine wrapping [`CausalQwen3`].
///
/// Supports both official `Qwen3-Reranker` `yes`/`no` log-odds scoring (`softmax([no, yes])[1]`)
/// and general scalar linear-head scoring over the final token hidden state, automatically reusing
/// shared query/instruction KV prefixes across candidate documents.
#[derive(Debug)]
pub struct Qwen3Reranker<B: Backend> {
    model: CausalQwen3<B>,
    scorer: RerankScorer,
}

impl<B: Backend> Qwen3Reranker<B> {
    /// Creates a `Qwen3-Reranker` configured for official `yes`/`no` log-odds scoring.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if `yes_token_id` or `no_token_id` is out of bounds for the
    /// model vocabulary or if both IDs are identical.
    pub fn new(model: CausalQwen3<B>, yes_token_id: u32, no_token_id: u32) -> Result<Self> {
        let vocab_size = model.config().vocab_size;
        if (yes_token_id as usize) >= vocab_size || (no_token_id as usize) >= vocab_size {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Reranker::new",
                reason: format!(
                    "yes_token_id ({yes_token_id}) and no_token_id ({no_token_id}) must be < \
                     vocab_size ({vocab_size})"
                ),
            }
            .into());
        }
        if yes_token_id == no_token_id {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Reranker::new",
                reason: format!(
                    "yes_token_id and no_token_id must be distinct (both {yes_token_id})"
                ),
            }
            .into());
        }
        Ok(Self {
            model,
            scorer: RerankScorer::YesNo {
                yes_token_id,
                no_token_id,
            },
        })
    }

    /// Creates a reranker that scores the final post-`final_norm` hidden state with a linear
    /// scalar head `sigmoid(dot(weights, h) + bias)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if `weights.len() != model.config().hidden_size`.
    pub fn with_scalar_head(model: CausalQwen3<B>, weights: Vec<f32>, bias: f32) -> Result<Self> {
        let hidden_size = model.config().hidden_size;
        if weights.len() != hidden_size {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Reranker::with_scalar_head",
                reason: format!(
                    "scalar head weight length {} does not match hidden_size ({hidden_size})",
                    weights.len()
                ),
            }
            .into());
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

    /// Returns total packed weight arena size in bytes.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.model.weight_bytes()
    }

    /// Returns maximum supported sequence length (KV slots).
    #[must_use]
    pub const fn max_kv_slots(&self) -> usize {
        self.model.max_kv_slots()
    }

    /// Returns the configured `yes` token ID when using `yes`/`no` log-odds scoring.
    #[must_use]
    pub const fn yes_token_id(&self) -> Option<u32> {
        match self.scorer {
            RerankScorer::YesNo { yes_token_id, .. } => Some(yes_token_id),
            RerankScorer::ScalarHead { .. } => None,
        }
    }

    /// Returns the configured `no` token ID when using `yes`/`no` log-odds scoring.
    #[must_use]
    pub const fn no_token_id(&self) -> Option<u32> {
        match self.scorer {
            RerankScorer::YesNo { no_token_id, .. } => Some(no_token_id),
            RerankScorer::ScalarHead { .. } => None,
        }
    }

    /// Releases device-private KV pool and scratchpad arena while idle.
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

    /// Scores one tokenized query-document prompt, reusing any matching KV prefix already cached
    /// in the underlying [`CausalQwen3`] engine.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if `token_ids` is empty, exceeds `max_kv_slots`, or GPU
    /// execution fails.
    pub fn score_pair_tokens(&mut self, token_ids: &[u32]) -> Result<f32> {
        if token_ids.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Reranker::score_pair_tokens",
                reason: "empty token slice".to_owned(),
            }
            .into());
        }
        let lcp = self.model.checkout_prefix_lcp(token_ids, 1);
        let tail = token_ids
            .get(lcp..)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "Qwen3Reranker::score_pair_tokens",
                reason: "prefix split out of bounds".to_owned(),
            })?;
        match &self.scorer {
            RerankScorer::YesNo {
                yes_token_id,
                no_token_id,
            } => {
                let logits = self.model.forward_last_logits(tail, lcp)?;
                self.model.save_prefix(token_ids, token_ids.len());
                let yes_logit = logits.get(*yes_token_id as usize).copied().ok_or_else(|| {
                    BackendError::InvalidArgs {
                        kernel: "Qwen3Reranker::score_pair_tokens",
                        reason: format!("yes_token_id ({yes_token_id}) out of logits bounds"),
                    }
                })?;
                let no_logit = logits.get(*no_token_id as usize).copied().ok_or_else(|| {
                    BackendError::InvalidArgs {
                        kernel: "Qwen3Reranker::score_pair_tokens",
                        reason: format!("no_token_id ({no_token_id}) out of logits bounds"),
                    }
                })?;
                Ok(yes_no_log_odds_score(yes_logit, no_logit))
            }
            RerankScorer::ScalarHead { weights, bias } => {
                let hidden = self.model.forward_last_hidden_f32(tail, lcp)?;
                self.model.save_prefix(token_ids, token_ids.len());
                let mut dot = f64::from(*bias);
                for (&w, &h) in weights.iter().zip(hidden.iter()) {
                    dot += f64::from(w) * f64::from(h);
                }
                Ok(stable_sigmoid_f64(dot))
            }
        }
    }

    /// Scores every tokenized query-document prompt in `pairs` and returns hits sorted by
    /// descending relevance score with deterministic lowest-index tie-breaking.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if any pair fails validation or GPU execution.
    pub fn rerank_tokenized(
        &mut self,
        pairs: &[&[u32]],
        top_n: Option<usize>,
    ) -> Result<Vec<RerankHit>> {
        let mut scores = Vec::with_capacity(pairs.len());
        for &pair in pairs {
            scores.push(self.score_pair_tokens(pair)?);
        }
        Ok(rank_scores(&scores, top_n))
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

        // Blank instruction falls back to the default instruction.
        assert_eq!(
            format_qwen3_rerank_prompt(Some("   "), "What is Rust?", "A systems language."),
            expected_default
        );

        // Custom instruction overrides default cleanly.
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
        // 3 tokens x 4 dims
        let hidden = vec![
            1.0_f32, 2.0, 3.0, 4.0, // token 0 (CLS)
            4.0, 5.0, 6.0, 7.0, // token 1
            7.0, 8.0, 9.0, 10.0, // token 2 (LastToken)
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

        // Validation failures
        assert!(pool_hidden_states(&hidden, 0, 4, Qwen3Pooling::LastToken).is_err());
        assert!(pool_hidden_states(&hidden, 3, 0, Qwen3Pooling::LastToken).is_err());
        assert!(pool_hidden_states(&hidden, 2, 4, Qwen3Pooling::Mean).is_err());
    }

    #[test]
    fn test_should_postprocess_matryoshka_truncation_and_l2_norm_with_zero_guard() {
        // Matryoshka truncation + L2 normalization
        let mut v = vec![3.0_f32, 4.0, 100.0, 200.0];
        postprocess_embedding(&mut v, Some(2), true).expect("truncate + norm");
        assert_eq!(v.len(), 2);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);

        // Truncation without normalization preserves raw values
        let mut raw = vec![3.0_f32, 4.0, 5.0];
        postprocess_embedding(&mut raw, Some(2), false).expect("truncate raw");
        assert_eq!(raw, vec![3.0, 4.0]);

        // Zero-vector guard: stays all zeros without producing NaN
        let mut zeros = vec![0.0_f32; 4];
        postprocess_embedding(&mut zeros, None, true).expect("zero guard");
        assert_eq!(zeros, vec![0.0; 4]);

        // Invalid dimensions and empty/non-finite inputs rejected
        let mut bad = vec![1.0_f32, 2.0];
        assert!(postprocess_embedding(&mut bad, Some(0), true).is_err());
        assert!(postprocess_embedding(&mut bad, Some(3), true).is_err());
        let mut empty: Vec<f32> = Vec::new();
        assert!(postprocess_embedding(&mut empty, None, true).is_err());
        let mut nan_vec = vec![1.0_f32, f32::NAN];
        assert!(postprocess_embedding(&mut nan_vec, None, true).is_err());
    }

    #[test]
    fn test_should_compute_numerically_stable_yes_no_log_odds_scores() {
        // Equal logits -> 0.5
        assert!((yes_no_log_odds_score(0.0, 0.0) - 0.5).abs() < 1e-6);
        assert!((yes_no_log_odds_score(1000.0, 1000.0) - 0.5).abs() < 1e-6);
        assert!((yes_no_log_odds_score(-1000.0, -1000.0) - 0.5).abs() < 1e-6);

        // Known difference: yes - no = 1.0 -> sigmoid(1.0)
        let expected = (1.0_f64 / (1.0 + (-1.0_f64).exp())) as f32;
        assert!((yes_no_log_odds_score(1000.0, 999.0) - expected).abs() < 1e-6);
        assert!((yes_no_log_odds_score(-999.0, -1000.0) - expected).abs() < 1e-6);

        // Extreme logits do not overflow or NaN
        assert_eq!(yes_no_log_odds_score(1000.0, -1000.0), 1.0);
        assert_eq!(yes_no_log_odds_score(-1000.0, 1000.0), 0.0);
        assert_eq!(yes_no_log_odds_score(f32::INFINITY, 0.0), 1.0);
        assert_eq!(yes_no_log_odds_score(0.0, f32::INFINITY), 0.0);
        assert_eq!(yes_no_log_odds_score(f32::INFINITY, f32::INFINITY), 0.5);
        assert_eq!(
            yes_no_log_odds_score(f32::NEG_INFINITY, f32::NEG_INFINITY),
            0.5
        );

        // NaN-safe
        assert_eq!(yes_no_log_odds_score(f32::NAN, 1.0), 0.0);
        assert_eq!(yes_no_log_odds_score(1.0, f32::NAN), 0.0);
        assert_eq!(yes_no_log_odds_score(f32::NAN, f32::NAN), 0.0);
    }

    #[test]
    fn test_should_rank_scores_descending_with_deterministic_lowest_index_tie_break() {
        let scores = [0.5_f32, 0.9, 0.5, 0.9, 0.1, f32::NAN];
        let ranked = rank_scores(&scores, None);
        let indices: Vec<usize> = ranked.iter().map(|h| h.index).collect();
        assert_eq!(indices, vec![1, 3, 0, 2, 4, 5]);
        assert_eq!(ranked[0].relevance_score, 0.9);
        assert_eq!(ranked[1].relevance_score, 0.9);

        let top2 = rank_scores(&scores, Some(2));
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].index, 1);
        assert_eq!(top2[1].index, 3);

        let top0 = rank_scores(&scores, Some(0));
        assert!(top0.is_empty());

        assert_eq!(
            Qwen3EmbedOptions::default().pooling,
            Qwen3Pooling::LastToken
        );
        assert!(Qwen3EmbedOptions::default().normalize);
        assert_eq!(Qwen3EmbedOptions::default().dimensions, None);
        assert_eq!(Qwen3EmbedOptions::default().instruction, None);
    }
}
