#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod ckpt;
pub mod image;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod metal;

use half::bf16;
use serde_json::json;
use tempfile::TempDir;
use tensa_embedding_gemma2::{
    EmbedInput, EmbedOptions, EmbedPart, EmbeddingGemma2Config, builtin_prompts,
};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Minimal `config.json` omitting optional fields (`embedding_dim`, `head_dim`, etc.) so default
/// constants are exercised.
pub fn minimal_config_json() -> serde_json::Value {
    json!({
        "model_type": "embedding_gemma2",
        "text_config": {
            "hidden_size": 512,
            "intermediate_size": 2048,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2
        }
    })
}

/// Base `config.json` with explicit `embedding_dim = 768` and `head_dim = 256`.
pub fn base_config_json() -> serde_json::Value {
    json!({
        "model_type": "embedding_gemma2",
        "text_config": {
            "hidden_size": 512,
            "embedding_dim": 768,
            "intermediate_size": 2048,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256
        }
    })
}

pub fn parse_cfg(val: &serde_json::Value) -> Result<EmbeddingGemma2Config, serde_json::Error> {
    let mut cfg: EmbeddingGemma2Config = serde_json::from_value(val.clone())?;
    cfg.prompts = builtin_prompts();
    Ok(cfg)
}

pub fn parse_config_with_prompts(val: &serde_json::Value) -> EmbeddingGemma2Config {
    parse_cfg(val).expect("valid EmbeddingGemma2Config JSON")
}

/// Writes `config.json` (and optional `config_sentence_transformers.json`) into a fresh tempdir.
pub fn write_config_dir(config_body: &str, st_body: Option<&str>) -> TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), config_body).expect("write config.json");
    if let Some(st) = st_body {
        std::fs::write(dir.path().join("config_sentence_transformers.json"), st)
            .expect("write config_sentence_transformers.json");
    }
    dir
}

pub fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    bytes
}

pub fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

pub fn assert_unit_norm(v: &[f32], tol: f32) {
    assert!(v.iter().all(|x| x.is_finite()), "non-finite embedding");
    let norm = l2_norm(v);
    assert!(
        (norm - 1.0).abs() <= tol,
        "expected unit norm ±{tol}, got {norm}"
    );
}

pub fn assert_unit_finite(v: &[f32]) {
    assert_unit_norm(v, 1e-4);
}

pub fn txt(s: &str) -> EmbedInput {
    EmbedInput::Text(s.to_owned())
}

pub fn mm(parts: Vec<EmbedPart>) -> EmbedInput {
    EmbedInput::Multimodal(parts)
}

pub fn mm_img(b64: String) -> EmbedInput {
    EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(b64)])
}

pub fn txt_part(s: &str) -> EmbedPart {
    EmbedPart::Text(s.to_owned())
}

pub fn img_part(b64: String) -> EmbedPart {
    EmbedPart::ImageBase64(b64)
}

pub fn opts_dim(dim: usize, normalize: bool) -> EmbedOptions {
    EmbedOptions {
        dimensions: Some(dim),
        normalize,
        ..EmbedOptions::default()
    }
}

pub fn opts_task(task: Option<&str>, title: Option<&str>) -> EmbedOptions {
    EmbedOptions {
        task: task.map(str::to_owned),
        title: title.map(str::to_owned),
        ..EmbedOptions::default()
    }
}
