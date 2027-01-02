//! Config JSON, synthetic tokenizer, and PNG image encoding helpers.

#![forbid(unsafe_code)]

use std::{io::Cursor, path::Path};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STD};
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use serde_json::json;
use tensa_strands_decider::{
    StrandsDeciderConfig,
    codes::{CODE_TOKEN_IDS, CODES},
};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

use super::TestResult;

const BASE_TEST_WORDS: &str = "user model <state> </state> <question </question> <options> \
                               </options> hello world <turn|> <bos> billing refund urgent alpha \
                               beta gamma delta low high A. B. C. 你好 世界 🚀";

/// Builds a synthetic WordLevel tokenizer using `Whitespace` pre-tokenization.
/// All vocabulary IDs sit in `0..64`, strictly disjoint from Gemma 4 control tokens.
pub fn make_wordlevel_tokenizer() -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let vocab = std::iter::once(("<unk>".to_owned(), 0_u32))
        .chain(
            BASE_TEST_WORDS
                .split_whitespace()
                .enumerate()
                .map(|(i, w)| (w.to_owned(), 10 + i as u32)),
        )
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<unk>".to_owned())
        .build()
        .map_err(|e| format!("wordlevel build: {e}"))?;
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(Whitespace));
    Ok(tok)
}

/// Builds a synthetic WordLevel tokenizer using `WhitespaceSplit` and `encode_special_tokens=true`.
pub fn make_whitespace_split_tokenizer() -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".to_owned(), json!(0));
    for (i, w) in BASE_TEST_WORDS.split_whitespace().enumerate() {
        vocab.insert(w.to_owned(), json!(10 + i));
    }
    let tok_json = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null, "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });
    let mut tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes())
        .map_err(|e| format!("tokenizer parse: {e}"))?;
    tok.set_encode_special_tokens(true);
    Ok(tok)
}

pub fn minimal_config_json(with_vision: bool) -> serde_json::Value {
    let mut top = json!({
        "model_type": "gemma4",
        "text_config": {
            "vocab_size": 262144, "hidden_size": 128, "intermediate_size": 256,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 32, "global_head_dim": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "enable_moe_block": false
        }
    });
    if with_vision {
        top["vision_config"] = json!({
            "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 16,
            "patch_size": 16, "pooling_kernel_size": 3, "position_embedding_size": 10240
        });
    }
    top
}

pub fn minimal_decision_config_json(
    inputs: &[&str],
    temp: f64,
    attn_mode: &str,
) -> serde_json::Value {
    json!({
        "interface": "strands-decider", "format_version": 1, "prompt": "strands-chat",
        "inputs": inputs, "codes": CODES.to_vec(), "token_ids": CODE_TOKEN_IDS.to_vec(),
        "temperature": temp, "final_logit_softcapping": 30.0,
        "attention_mode": attn_mode, "pooling": "last", "max_length_validated": 4096
    })
}

/// Minimal `decision_config.json` omitting optional fields so serde defaults are exercised.
pub fn minimal_decision_config_defaults_json(inputs: &[&str]) -> serde_json::Value {
    json!({
        "interface": "strands-decider", "prompt": "strands-chat", "inputs": inputs,
        "codes": CODES.to_vec(), "token_ids": CODE_TOKEN_IDS.to_vec(), "temperature": 1.15
    })
}

pub fn write_config_pair(
    dir: &Path,
    config: &serde_json::Value,
    decision: &serde_json::Value,
) -> TestResult {
    std::fs::write(dir.join("config.json"), serde_json::to_string(config)?)?;
    std::fs::write(
        dir.join("decision_config.json"),
        serde_json::to_string(decision)?,
    )?;
    Ok(())
}

pub fn load_minimal_config(
    with_vision: bool,
) -> Result<StrandsDeciderConfig, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let inputs: &[&str] = if with_vision {
        &["text", "image"]
    } else {
        &["text"]
    };
    write_config_pair(
        dir.path(),
        &minimal_config_json(with_vision),
        &minimal_decision_config_json(inputs, 1.25, "prefix_bidir"),
    )?;
    Ok(StrandsDeciderConfig::load_from_dir(dir.path())?)
}

pub fn encode_solid_png_b64(
    w: u32,
    h: u32,
    rgb: [u8; 3],
) -> Result<String, Box<dyn std::error::Error>> {
    let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, Rgb(rgb)));
    let mut bytes = Cursor::new(Vec::new());
    img.write_to(&mut bytes, ImageFormat::Png)?;
    Ok(BASE64_STD.encode(bytes.into_inner()))
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// Crafts a minimal PNG header with arbitrary width/height for dimension-guard testing.
pub fn craft_png_ihdr(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    out.extend_from_slice(&13_u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc32_ieee(&ihdr).to_be_bytes());
    out.extend_from_slice(&0_u32.to_be_bytes());
    out.extend_from_slice(b"IEND");
    out.extend_from_slice(&crc32_ieee(b"IEND").to_be_bytes());
    out
}
