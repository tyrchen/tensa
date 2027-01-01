//! Declarative cross-encoder document reranking backend (`CrossEncoderRerankBackend`,
//! `CrossEncoderRerankLoader`) powered by [`tensa_model_kit::BidirectionalEncoder`] for
//! `BAAI/bge-reranker-v2-m3`, `xlm-roberta`, `roberta`, `bert`, and `modernbert` rerankers.
#![forbid(unsafe_code)]

#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
use tensa::ops::LoadTimeQuantBits;
#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
use tensa_model_kit::BidirectionalEncoder;
#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
use tensa_runtime::{
    LoadedModel, ModelDescriptor, ModelLoader, Result as RuntimeResult, RuntimeError,
};

#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
use super::{LoadedReranker, RerankBackend, RerankOutput};

/// Default model ID advertised for cross-encoder rerankers (e.g. `BAAI/bge-reranker-v2-m3`).
pub const DEFAULT_CROSS_ENCODER_RERANK_MODEL_ID: &str = "bge-reranker-v2-m3";
/// Official Hugging Face repository for `BAAI/bge-reranker-v2-m3`.
pub const BGE_RERANKER_V2_M3_HF_REPO: &str = "BAAI/bge-reranker-v2-m3";

/// Validates a `POST /v1/rerank` request against DoS length and count bounds and extracts document
/// texts.
pub(crate) fn validate_rerank_request(req: &super::RerankRequest) -> Result<Vec<String>, String> {
    if let Some(ref m) = req.model
        && (m.len() > super::MAX_MODEL_ID_BYTES || m.bytes().any(|b| b < 0x20 || b == 0x7f))
    {
        return Err(format!(
            "`model` must be <= {} bytes with no control characters",
            super::MAX_MODEL_ID_BYTES
        ));
    }
    if req.query.trim().is_empty() || req.query.len() > super::MAX_QUERY_BYTES {
        return Err(format!(
            "`query` must be non-empty and <= {} bytes",
            super::MAX_QUERY_BYTES
        ));
    }
    if req.documents.is_empty() || req.documents.len() > super::MAX_DOCUMENTS {
        return Err(format!(
            "`documents` count must be in 1..={}, got {}",
            super::MAX_DOCUMENTS,
            req.documents.len()
        ));
    }
    if req.top_n == Some(0) {
        return Err("`top_n` must be >= 1".to_owned());
    }
    if req
        .instruction
        .as_ref()
        .is_some_and(|s| s.len() > super::MAX_INSTRUCTION_BYTES)
    {
        return Err(format!(
            "`instruction` exceeds {} bytes",
            super::MAX_INSTRUCTION_BYTES
        ));
    }
    let mut documents = Vec::with_capacity(req.documents.len());
    for (idx, doc) in req.documents.iter().enumerate() {
        let text = doc.as_text();
        if text.len() > super::MAX_DOC_BYTES {
            return Err(format!(
                "`documents[{idx}]` exceeds {} bytes",
                super::MAX_DOC_BYTES
            ));
        }
        documents.push(text.to_owned());
    }
    Ok(documents)
}

/// Sorts document scores descending with deterministic lowest-index tie-breaking and NaN-last
/// ordering.
pub(crate) fn sort_rerank_scores(scores: &[f32], top_n: Option<usize>) -> Vec<(usize, f32)> {
    use std::cmp::Ordering;
    let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|(ia, a), (ib, b)| {
        let ord = match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => b.partial_cmp(a).unwrap_or(Ordering::Equal),
        };
        ord.then_with(|| ia.cmp(ib))
    });
    if let Some(limit) = top_n {
        ranked.truncate(limit);
    }
    ranked
}

/// Resolves the newest cached Hugging Face snapshot for `repo_id`.
#[cfg(feature = "rerank")]
#[allow(clippy::disallowed_methods)]
pub(crate) fn find_cached_rerank_snapshot(repo_id: &str) -> Option<std::path::PathBuf> {
    let env_dir = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
    };
    let hub = env_dir("HF_HUB_CACHE")
        .or_else(|| env_dir("HF_HOME").map(|p| p.join("hub")))
        .or_else(|| env_dir("HOME").map(|p| p.join(".cache/huggingface/hub")))?;
    let snapshots = hub
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots");
    let mut dirs: Vec<std::path::PathBuf> = std::fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.join("config.json").is_file()
                && p.join("tokenizer.json").is_file()
                && (p.join("model.safetensors").is_file()
                    || p.join("model.safetensors.index.json").is_file())
        })
        .collect();
    dirs.sort();
    dirs.pop()
}

/// Truncates a tokenized `(query, document)` cross-encoder sequence to `max_len`, preserving the
/// trailing closing separator token (`</s>` / `[SEP]`) when truncation occurs.
#[must_use]
pub(crate) fn truncate_cross_encoder_pair(ids: &[u32], max_len: usize) -> Vec<u32> {
    if max_len == 0 || ids.is_empty() {
        return Vec::new();
    }
    if ids.len() <= max_len {
        return ids.to_vec();
    }
    let mut out = ids[..max_len].to_vec();
    if max_len >= 2
        && let Some(&sep) = ids.last()
    {
        out[max_len - 1] = sep;
    }
    out
}

/// GPU-resident cross-encoder reranking backend (`BAAI/bge-reranker-v2-m3`, `xlm-roberta`,
/// `bert`, `modernbert`) implementing [`RerankBackend`] for `POST /v1/rerank`.
#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
#[derive(Debug)]
pub struct CrossEncoderRerankBackend {
    tokenizer: tokenizers::Tokenizer,
    encoder: Arc<BidirectionalEncoder<tensa::DefaultBackend>>,
    memory_bytes: u64,
}

#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
impl CrossEncoderRerankBackend {
    /// Wraps an already-loaded cross-encoder [`BidirectionalEncoder`] and its Hugging Face
    /// [`tokenizers::Tokenizer`].
    ///
    /// # Errors
    ///
    /// Returns an error string if the loaded checkpoint does not carry a classification head.
    pub fn new(
        tokenizer: tokenizers::Tokenizer,
        encoder: Arc<BidirectionalEncoder<tensa::DefaultBackend>>,
    ) -> Result<Self, String> {
        if !encoder.has_classifier_head() {
            return Err(
                "cross-encoder reranker checkpoint does not contain a classification head"
                    .to_owned(),
            );
        }
        let memory_bytes = u64::try_from(encoder.memory_bytes()).unwrap_or(u64::MAX);
        Ok(Self {
            tokenizer,
            encoder,
            memory_bytes,
        })
    }
}

#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
impl RerankBackend for CrossEncoderRerankBackend {
    fn score_documents(
        &self,
        query: &str,
        documents: &[String],
        instruction: Option<&str>,
    ) -> Result<RerankOutput, String> {
        let max_len = self.encoder.config().max_position_embeddings;
        let effective_query = match instruction.map(str::trim).filter(|s| !s.is_empty()) {
            Some(inst) => format!("{inst}\n{query}"),
            None => query.to_owned(),
        };

        let mut scores = Vec::with_capacity(documents.len());
        let mut total_tokens = 0_usize;

        for doc in documents {
            let enc = self
                .tokenizer
                .encode((effective_query.as_str(), doc.as_str()), true)
                .map_err(|e| format!("cross-encoder tokenization failed: {e}"))?;
            let pair_ids = truncate_cross_encoder_pair(enc.get_ids(), max_len);
            if pair_ids.is_empty() {
                return Err("tokenized cross-encoder pair is empty".to_owned());
            }
            total_tokens = total_tokens.saturating_add(pair_ids.len());
            let score = self
                .encoder
                .score_cross_encoder_detailed(&pair_ids)
                .map_err(|e| format!("cross-encoder forward failed: {e}"))?;
            scores.push(score.sigmoid);
        }

        Ok(RerankOutput {
            scores,
            total_tokens,
        })
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        let cfg = self.encoder.config();
        BTreeMap::from([
            (
                "engine".to_owned(),
                "tensa-model-kit-cross-encoder".to_owned(),
            ),
            ("model_type".to_owned(), cfg.model_type.clone()),
            ("hidden_size".to_owned(), cfg.hidden_size.to_string()),
            (
                "max_position_embeddings".to_owned(),
                cfg.max_position_embeddings.to_string(),
            ),
        ])
    }
}

/// On-demand [`ModelLoader`] for cross-encoder reranker checkpoints (`BAAI/bge-reranker-v2-m3`,
/// `xlm-roberta`, `bert`, `modernbert`) sharing the host GPU backend.
#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
#[derive(Debug)]
pub struct CrossEncoderRerankLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    default_quant: LoadTimeQuantBits,
}

#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
impl CrossEncoderRerankLoader {
    /// Creates a new on-demand cross-encoder reranker loader.
    #[must_use]
    pub const fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self {
            backend,
            model_dir,
            default_quant: LoadTimeQuantBits::None,
        }
    }

    /// Overrides load-time quantization policy for dense linear projections.
    #[must_use]
    pub const fn with_default_quant(mut self, quant: LoadTimeQuantBits) -> Self {
        self.default_quant = quant;
        self
    }
}

#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
impl ModelLoader for CrossEncoderRerankLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let load_err = |reason: String| RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason,
        };
        let tok_path = self.model_dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| load_err(format!("failed to load {}: {e}", tok_path.display())))?;
        let encoder = BidirectionalEncoder::load_from_dir(
            Arc::clone(&self.backend),
            &self.model_dir,
            self.default_quant,
        )
        .map_err(|e| load_err(e.to_string()))?;
        let engine = Arc::new(
            CrossEncoderRerankBackend::new(tokenizer, Arc::new(encoder)).map_err(load_err)?,
        );
        Ok(Box::new(LoadedReranker::with_gpu_backend(
            desc.id.clone(),
            engine,
            Arc::clone(&self.backend),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::truncate_cross_encoder_pair;

    #[test]
    fn test_truncate_cross_encoder_pair_preserves_closing_sep() {
        assert_eq!(
            truncate_cross_encoder_pair(&[0, 10, 20, 2], 8),
            vec![0, 10, 20, 2]
        );
        assert_eq!(
            truncate_cross_encoder_pair(&[0, 10, 20, 30, 40, 2], 4),
            vec![0, 10, 20, 2]
        );
        assert!(truncate_cross_encoder_pair(&[], 4).is_empty());
        assert!(truncate_cross_encoder_pair(&[0, 1], 0).is_empty());
    }
}
