//! Offline classification for declarative bidirectional encoder checkpoints
//! (`xlm-roberta`, `roberta`, `bert`, `modernbert`) distinguishing Bi-Encoder Embeddings
//! (`BAAI/bge-m3`, `BAAI/bge-large-en-v1.5`, `ModernBERT`) from Cross-Encoder Rerankers
//! (`BAAI/bge-reranker-v2-m3`, `*ForSequenceClassification`) without reading weight payloads.
#![forbid(unsafe_code)]

use std::path::Path;

use tensa_core::SafetensorsRepo;
use tensa_server::host::{has_complete_safetensors, is_populated_file, read_small_file};

use super::MinimalCheckpointConfig;

/// Offline classification for bidirectional transformer encoder checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EncoderCheckpointKind {
    /// Dense bidirectional text encoder (`POST /v1/embeddings`).
    BiEncoderEmbed,
    /// Cross-encoder sequence classification reranker (`POST /v1/rerank`).
    CrossEncoderRerank,
}

fn normalize_name(id: &str) -> String {
    id.rsplit("--")
        .next()
        .unwrap_or(id)
        .to_ascii_lowercase()
        .replace(['-', '_', '.'], "")
}

fn is_supported_encoder_config(cfg: &MinimalCheckpointConfig) -> bool {
    if let Some(mt) = cfg.model_type.as_deref() {
        let low = mt.trim().to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "xlm-roberta" | "xlm_roberta" | "xlmroberta" | "roberta" | "bert" | "modernbert"
        ) {
            return true;
        }
        return false;
    }
    cfg.architectures.iter().any(|arch| {
        arch.starts_with("XLMRoberta")
            || arch.starts_with("Roberta")
            || arch.starts_with("Bert")
            || arch.starts_with("ModernBert")
    })
}

/// Inspects only SafeTensors JSON headers (zero weight payload reads) to detect cross-encoder
/// classification heads (`classifier.out_proj.weight` or `classifier.weight`).
fn has_safetensors_classifier_head(dir: &Path) -> bool {
    let Ok(repo) = SafetensorsRepo::open(dir) else {
        return false;
    };
    repo.contains("classifier.out_proj.weight") || repo.contains("classifier.weight")
}

pub(crate) fn classify_encoder_from_config(
    canonical_id: &str,
    hint_name: &str,
    dir: &Path,
    cfg: &MinimalCheckpointConfig,
) -> Option<EncoderCheckpointKind> {
    if !is_supported_encoder_config(cfg) {
        return None;
    }
    let has_seq_cls_arch = cfg
        .architectures
        .iter()
        .any(|a| a.contains("ForSequenceClassification"));
    let hint_norm = normalize_name(hint_name);
    let id_norm = normalize_name(canonical_id);
    let name_indicates_rerank = hint_norm.contains("rerank") || id_norm.contains("rerank");
    if has_seq_cls_arch || name_indicates_rerank || has_safetensors_classifier_head(dir) {
        return Some(EncoderCheckpointKind::CrossEncoderRerank);
    }
    Some(EncoderCheckpointKind::BiEncoderEmbed)
}

/// Offline detector classifying complete `xlm-roberta`, `roberta`, `bert`, and `modernbert`
/// checkpoints into [`EncoderCheckpointKind::CrossEncoderRerank`] or
/// [`EncoderCheckpointKind::BiEncoderEmbed`] without reading any weight payloads.
#[must_use]
pub fn detect_encoder_checkpoint_with_hint(
    canonical_id: &str,
    hint_name: &str,
    dir: &Path,
) -> Option<EncoderCheckpointKind> {
    if !is_populated_file(&dir.join("config.json"))
        || !is_populated_file(&dir.join("tokenizer.json"))
        || !has_complete_safetensors(dir)
    {
        return None;
    }
    let cfg_bytes = read_small_file(&dir.join("config.json"), 1 << 20)?;
    let cfg: MinimalCheckpointConfig = serde_json::from_slice(&cfg_bytes).ok()?;
    classify_encoder_from_config(canonical_id, hint_name, dir, &cfg)
}

/// Convenience wrapper around [`detect_encoder_checkpoint_with_hint`] using `canonical_id` as both
/// ID and hint.
#[must_use]
pub fn detect_encoder_checkpoint(canonical_id: &str, dir: &Path) -> Option<EncoderCheckpointKind> {
    detect_encoder_checkpoint_with_hint(canonical_id, canonical_id, dir)
}
