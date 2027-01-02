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

pub mod ckpt;
pub mod config;
pub mod image;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod metal;
pub mod tokenizer;

use std::path::PathBuf;

use tensa_qwen4::core::{
    ChatMessage, CoreError, DenseBits, LmHeadBits, MultimodalChatMessage, MultimodalPart, PleBits,
    ServerConfig, VocabFilter,
};

pub fn valid_server_config() -> ServerConfig {
    let mut cfg = ServerConfig::default();
    cfg.model_dir = PathBuf::from("/models/qwen4-35b-a3b");
    cfg
}

pub fn load_yaml_config(yaml: &str) -> tensa_qwen4::core::Result<ServerConfig> {
    let dir = tempfile::tempdir().expect("tempdir yaml");
    let path = dir.path().join("server.yaml");
    std::fs::write(&path, yaml).expect("write yaml");
    ServerConfig::load(Some(&path))
}

pub fn profile_settings_of(
    cfg: &ServerConfig,
) -> (DenseBits, VocabFilter, LmHeadBits, PleBits, bool) {
    (
        cfg.dense_bits,
        cfg.vocab_filter,
        cfg.lm_head_bits,
        cfg.ple_bits,
        cfg.ple_resident,
    )
}

pub fn assert_validation_field<T: std::fmt::Debug>(
    res: tensa_qwen4::core::Result<T>,
    expected_field: &str,
) {
    match res {
        Err(CoreError::Validation { field, .. }) => {
            assert_eq!(
                field, expected_field,
                "unexpected validation field: got `{field}`, expected `{expected_field}`"
            );
        }
        other => panic!("expected CoreError::Validation for `{expected_field}`, got {other:?}"),
    }
}

pub fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    }
}

pub fn mm_msg(role: &str, parts: Vec<MultimodalPart>) -> MultimodalChatMessage {
    MultimodalChatMessage {
        role: role.to_owned(),
        parts,
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    }
}

pub fn mm_text(text: &str) -> MultimodalPart {
    MultimodalPart::Text {
        text: text.to_owned(),
    }
}

pub fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

pub fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}
