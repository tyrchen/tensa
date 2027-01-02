#![forbid(unsafe_code)]
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

use serde_json::{Value, json};
use tensa_qwen4::engine::{TextConfig, VisionConfig};

pub fn default_vision_config() -> VisionConfig {
    serde_json::from_str("{}").expect("default VisionConfig")
}

/// Compact 2-layer hybrid (`linear_attention` + `full_attention`) `TextConfig` JSON used by
/// synthetic checkpoint builders and fast GPU parity tests.
pub fn tiny_2layer_text_config_json() -> Value {
    json!({
        "hidden_size": 256, "num_hidden_layers": 2, "vocab_size": 256, "rms_norm_eps": 1e-6,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 256,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "num_experts": 32, "num_experts_per_tok": 8,
        "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
        "layer_types": ["linear_attention", "full_attention"],
        "indexer_n_heads": 4, "indexer_head_dim": 128,
        "indexer_compress_ratio": 4, "indexer_budget": 2048,
        "hc_count": 4, "hc_lowrank_dim": 64, "ple_layer_ids": [],
        "ngram_size": 3, "heads_per_ngram": 4, "eos_token_id": [255],
        "rope_parameters": { "partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0 }
    })
}

pub fn tiny_2layer_text_config() -> TextConfig {
    serde_json::from_value(tiny_2layer_text_config_json()).expect("tiny 2-layer TextConfig")
}

/// 4-layer 3:1 GDN:QSA `TextConfig` with 1 PLE layer used by cache lifecycle and KV snapshot tests.
pub fn tiny_4layer_text_config(include_rope: bool) -> TextConfig {
    let mut val = json!({
        "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 1024, "rms_norm_eps": 1e-6,
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "linear_num_key_heads": 4, "linear_num_value_heads": 8,
        "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
        "num_experts": 8, "num_experts_per_tok": 2,
        "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "indexer_n_heads": 4, "indexer_head_dim": 128,
        "indexer_compress_ratio": 4, "indexer_budget": 2048,
        "hc_count": 4, "hc_lowrank_dim": 32, "ple_conv_kernel_size": 3, "ple_layer_ids": [1],
        "ngram_size": 3, "heads_per_ngram": 4
    });
    if include_rope {
        val["rope_parameters"] =
            json!({ "partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0 });
    }
    serde_json::from_value(val).expect("tiny 4-layer TextConfig")
}

/// 8-layer sample `TextConfig` JSON used for CPU config/RoPE/DFlash2/fingerprint tests.
pub fn sample_8layer_text_config_json() -> Value {
    json!({
        "hidden_size": 256, "num_hidden_layers": 8, "vocab_size": 1024, "rms_norm_eps": 1e-6,
        "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256,
        "hc_count": 4, "hc_lowrank_dim": 64, "num_experts": 32, "num_experts_per_tok": 8,
        "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
        "linear_num_key_heads": 4, "linear_num_value_heads": 8,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "ple_layer_ids": [2, 6], "ngram_size": 3, "heads_per_ngram": 4,
        "ngram_vocab_size_base": 1000, "seed": 4242,
        "rope_parameters": { "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25 }
    })
}

pub fn sample_8layer_text_config() -> TextConfig {
    serde_json::from_value(sample_8layer_text_config_json()).expect("valid 8-layer TextConfig")
}

/// Full 40-layer Qwen4-35B-A3B `TextConfig` for 1M-context memory accounting tests.
pub fn qwen4_35b_text_config() -> anyhow::Result<TextConfig> {
    let layer_types: Vec<&str> = (0..40)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    Ok(serde_json::from_value(json!({
        "hidden_size": 2048, "num_hidden_layers": 40, "vocab_size": 248_320, "rms_norm_eps": 1e-6,
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "layer_types": layer_types, "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "num_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
        "hc_count": 4, "hc_lowrank_dim": 128, "ngram_size": 3, "heads_per_ngram": 8,
        "ple_conv_kernel_size": 3, "ple_layer_ids": [1],
        "indexer_n_heads": 4, "indexer_head_dim": 128,
        "indexer_compress_ratio": 4, "indexer_budget": 2048,
        "rope_parameters": { "partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0 }
    }))?)
}
