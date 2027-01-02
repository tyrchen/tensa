//! Offline Hugging Face checkpoint detector for declarative Vision-Language Models
//! (`qwen2_5_vl`, `qwen2_vl`, `qwen3_vl`, `qwen3_vl_moe`, `pixtral`, `mistral3`, `llava_next`,
//! `llava`, `paligemma`, `gemma3` vision, and generic `SigLIP2` + `DecoderBlueprint` checkpoints).
#![forbid(unsafe_code)]

use std::path::Path;

use serde_json::Value;
use tensa_server::host::{has_complete_safetensors, is_populated_file, read_small_file};

use super::{MinimalCheckpointConfig, qwen3_specialized::classify_qwen3_specialized_from_config};

fn normalize_name(hint: &str) -> String {
    hint.rsplit("--")
        .next()
        .unwrap_or(hint)
        .to_ascii_lowercase()
        .replace(['-', '_', '.'], "")
}

/// Offline detector for declarative Blueprint VLM checkpoints without reading weight payloads.
///
/// Explicitly excludes specialized flagship families (`qwen4`, `gemma4`, `inkling2`, `nemotron`,
/// `mla-lm`, `unlimited_svg`, `embeddinggemma2`, `qwen3-embedding`, `qwen3-reranker`) so plugin
/// precedence remains unambiguous.
#[must_use]
pub fn is_blueprint_vlm_checkpoint_with_hint(hint_name: &str, dir: &Path) -> bool {
    let has = |name: &str| is_populated_file(&dir.join(name));
    if !has("config.json") || !has("tokenizer.json") || !has_complete_safetensors(dir) {
        return false;
    }
    let norm = normalize_name(hint_name);
    for reserved in [
        "unlimitedsvg",
        "embeddinggemma2",
        "qwen4",
        "gemma4",
        "inkling2",
        "nemotron",
        "cascade3",
    ] {
        if norm.starts_with(reserved) {
            return false;
        }
    }
    let Some(cfg_bytes) = read_small_file(&dir.join("config.json"), 1 << 20) else {
        return false;
    };
    if let Ok(minimal) = serde_json::from_slice::<MinimalCheckpointConfig>(&cfg_bytes) {
        if classify_qwen3_specialized_from_config(hint_name, dir, &minimal).is_some() {
            return false;
        }
        if minimal
            .architectures
            .iter()
            .any(|a| a.contains("ForSequenceClassification"))
        {
            return false;
        }
    }
    let Ok(root) = serde_json::from_slice::<Value>(&cfg_bytes) else {
        return false;
    };
    let Some(obj) = root.as_object() else {
        return false;
    };
    let Some(vision_obj) = obj.get("vision_config").and_then(Value::as_object) else {
        return false;
    };

    let root_mt = obj
        .get("model_type")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    if matches!(
        root_mt.as_deref(),
        Some(
            "qwen4"
                | "qwen4_moe"
                | "qwen4_text"
                | "gemma4"
                | "gemma4_text"
                | "inkling2_loop"
                | "inkling2_loop_text"
                | "nemotron_h"
                | "deepseek_v2"
                | "deepseek_v3"
                | "moonlight"
        )
    ) {
        return false;
    }

    if matches!(
        root_mt.as_deref(),
        Some(
            "qwen2_5_vl"
                | "qwen2_vl"
                | "qwen3_vl"
                | "qwen3_vl_moe"
                | "pixtral"
                | "mistral3"
                | "llava_next"
                | "llava"
                | "paligemma"
                | "gemma3"
                | "internvl_chat"
        )
    ) {
        return true;
    }

    let vision_mt = vision_obj
        .get("model_type")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    let supported_vision = matches!(
        vision_mt.as_deref(),
        Some(
            "siglip_vision_model"
                | "siglip2_vision_model"
                | "siglip"
                | "siglip2"
                | "qwen2_5_vl"
                | "qwen2_5_vl_vision"
                | "qwen3_vl"
                | "qwen3_vl_vision"
                | "qwen2_vl"
                | "qwen2_vl_vision"
                | "pixtral"
                | "pixtral_vision"
        )
    );
    if !supported_vision {
        return false;
    }

    let text_mt = obj
        .get("text_config")
        .and_then(Value::as_object)
        .and_then(|t| t.get("model_type"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .or(root_mt);
    matches!(
        text_mt.as_deref(),
        Some(
            "llama"
                | "llama4"
                | "llama4_text"
                | "smollm"
                | "smollm3"
                | "mistral"
                | "mistral3"
                | "qwen2"
                | "qwen3"
                | "qwen3_moe"
                | "qwen2_moe"
                | "mixtral"
                | "glm4"
                | "glm"
                | "chatglm"
                | "gemma"
                | "gemma2"
                | "gemma3"
                | "gemma3_text"
        )
    )
}

/// Convenience wrapper around [`is_blueprint_vlm_checkpoint_with_hint`] using the directory name as
/// the hint.
#[must_use]
pub fn is_blueprint_vlm_checkpoint(dir: &Path) -> bool {
    let hint = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
    is_blueprint_vlm_checkpoint_with_hint(hint, dir)
}
