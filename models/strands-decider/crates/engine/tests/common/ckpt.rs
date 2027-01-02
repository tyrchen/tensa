//! Synthetic kernel-aligned 4-layer Gemma 4 Strands Decider checkpoint builder.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;
use tempfile::TempDir;
use tensa_strands_decider::codes::{CODE_TOKEN_IDS, CODES, MAX_CODES};

const CHECKPOINT_WORDS: &str = "user model <state> </state> <question </question> <options> \
                                </options> billing refund urgent alpha beta gamma low high \
                                tenant_a tenant_b tenant_c invoice fraud support vip cancel \
                                upgrade renew shipping delay ok critical";

pub fn bf16_bytes(count: usize, seed: f32, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = (((i as f32) * 0.031 + seed).sin()) * scale;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn bf16_norm_bytes(count: usize, seed: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = 1.0 + (((i as f32) * 0.07 + seed).cos()) * 0.05;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

struct TensorBag {
    prefix: &'static str,
    tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)>,
}

impl TensorBag {
    fn new(prefix: &'static str) -> Self {
        Self {
            prefix,
            tensors: BTreeMap::new(),
        }
    }

    fn weight(&mut self, rel: &str, shape: Vec<usize>, seed: f32, scale: f32) {
        let elems: usize = shape.iter().product();
        self.tensors.insert(
            format!("{}.{rel}", self.prefix),
            (shape, bf16_bytes(elems, seed, scale)),
        );
    }

    fn norm(&mut self, rel: &str, len: usize, seed: f32) {
        self.tensors.insert(
            format!("{}.{rel}", self.prefix),
            (vec![len], bf16_norm_bytes(len, seed)),
        );
    }

    fn raw(&mut self, rel: &str, shape: Vec<usize>, bytes: Vec<u8>) {
        self.tensors
            .insert(format!("{}.{rel}", self.prefix), (shape, bytes));
    }
}

/// Builds a tiny, kernel-aligned 4-layer Gemma 4 Strands Decider checkpoint on disk:
/// `d=128`, `inter=256`, `ple_dim=32`, `vocab=128` (accommodating control token IDs 2/105/106),
/// 2 non-shared layers (`sliding`, `full`) + 2 KV-shared double-wide MLP layers.
pub fn build_synthetic_checkpoint_dir() -> Result<TempDir, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let (d, inter, ple_dim, vocab, num_layers) = (128, 256, 32, 128, 4);
    let (n_heads, sl_kvh, fl_kvh, sl_hd, fl_hd) = (4, 2, 1, 128, 256);

    let config_json = json!({
        "model_type": "gemma4",
        "text_config": {
            "hidden_size": d, "intermediate_size": inter, "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads, "num_key_value_heads": sl_kvh,
            "num_global_key_value_heads": fl_kvh, "head_dim": sl_hd, "global_head_dim": fl_hd,
            "sliding_window": 512, "max_position_embeddings": 8192, "attention_k_eq_v": false,
            "hidden_size_per_layer_input": ple_dim, "num_kv_shared_layers": 2,
            "use_double_wide_mlp": true, "enable_moe_block": false, "tie_word_embeddings": true,
            "vocab_size": vocab, "vocab_size_per_layer_input": vocab, "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0, "bos_token_id": 2, "pad_token_id": 0,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {
                "sliding_attention": { "rope_theta": 10000.0, "partial_rotary_factor": 1.0, "rope_type": "default" },
                "full_attention": { "rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional" }
            }
        }
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config_json)?,
    )?;

    let dec_json = json!({
        "interface": "strands-decider", "format_version": 1, "prompt": "strands-chat",
        "inputs": ["text"], "codes": CODES.to_vec(), "token_ids": CODE_TOKEN_IDS.to_vec(),
        "temperature": 1.25, "final_logit_softcapping": 30.0,
        "attention_mode": "prefix_bidir", "pooling": "last", "max_length_validated": 4096
    });
    std::fs::write(
        dir.path().join("decision_config.json"),
        serde_json::to_string_pretty(&dec_json)?,
    )?;

    let mut vocab_map = serde_json::Map::new();
    vocab_map.insert("<unk>".to_owned(), json!(0));
    for (i, word) in CHECKPOINT_WORDS.split_whitespace().enumerate() {
        vocab_map.insert(word.to_owned(), json!(10 + i));
    }
    let tok_json = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null, "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab_map, "unk_token": "<unk>" }
    });
    std::fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_string(&tok_json)?,
    )?;

    let readout_bytes = bf16_bytes(MAX_CODES * d, 0.42, 0.12);
    let readout_views = BTreeMap::from([(
        "weight".to_owned(),
        TensorView::new(Dtype::BF16, vec![MAX_CODES, d], &readout_bytes)?,
    )]);
    safetensors::serialize_to_file(
        &readout_views,
        None,
        &dir.path().join("readout.safetensors"),
    )?;

    let mut bag = TensorBag::new("model.language_model");
    bag.weight("embed_tokens.weight", vec![vocab, d], 0.1, 0.15);
    bag.weight(
        "embed_tokens_per_layer.weight",
        vec![vocab, num_layers * ple_dim],
        0.2,
        0.12,
    );
    bag.weight(
        "per_layer_model_projection.weight",
        vec![num_layers * ple_dim, d],
        0.3,
        0.08,
    );
    bag.norm("per_layer_projection_norm.weight", ple_dim, 0.4);
    bag.norm("norm.weight", d, 0.5);

    for l in 0..num_layers {
        let (is_full, is_shared) = (l % 2 == 1, l >= 2);
        let hd = if is_full { fl_hd } else { sl_hd };
        let kvh = if is_full { fl_kvh } else { sl_kvh };
        let inter_l = if is_shared { inter * 2 } else { inter };
        let s = (l + 1) as f32;
        let lp = format!("layers.{l}");

        bag.norm(&format!("{lp}.input_layernorm.weight"), d, s + 0.1);
        bag.norm(&format!("{lp}.self_attn.q_norm.weight"), hd, s + 0.2);
        bag.weight(
            &format!("{lp}.self_attn.q_proj.weight"),
            vec![n_heads * hd, d],
            s + 0.3,
            0.06,
        );
        if !is_shared {
            bag.weight(
                &format!("{lp}.self_attn.k_proj.weight"),
                vec![kvh * hd, d],
                s + 0.4,
                0.06,
            );
            bag.weight(
                &format!("{lp}.self_attn.v_proj.weight"),
                vec![kvh * hd, d],
                s + 0.5,
                0.06,
            );
            bag.norm(&format!("{lp}.self_attn.k_norm.weight"), hd, s + 0.6);
        }
        bag.weight(
            &format!("{lp}.self_attn.o_proj.weight"),
            vec![d, n_heads * hd],
            s + 0.7,
            0.06,
        );
        bag.norm(&format!("{lp}.post_attention_layernorm.weight"), d, s + 0.8);
        bag.norm(
            &format!("{lp}.pre_feedforward_layernorm.weight"),
            d,
            s + 0.9,
        );
        bag.weight(
            &format!("{lp}.mlp.gate_proj.weight"),
            vec![inter_l, d],
            s + 1.0,
            0.06,
        );
        bag.weight(
            &format!("{lp}.mlp.up_proj.weight"),
            vec![inter_l, d],
            s + 1.1,
            0.06,
        );
        bag.weight(
            &format!("{lp}.mlp.down_proj.weight"),
            vec![d, inter_l],
            s + 1.2,
            0.06,
        );
        bag.norm(
            &format!("{lp}.post_feedforward_layernorm.weight"),
            d,
            s + 1.3,
        );
        bag.weight(
            &format!("{lp}.per_layer_input_gate.weight"),
            vec![ple_dim, d],
            s + 1.4,
            0.06,
        );
        bag.weight(
            &format!("{lp}.per_layer_projection.weight"),
            vec![d, ple_dim],
            s + 1.5,
            0.06,
        );
        bag.norm(
            &format!("{lp}.post_per_layer_input_norm.weight"),
            d,
            s + 1.6,
        );
        bag.raw(
            &format!("{lp}.layer_scalar"),
            vec![1],
            bf16::from_f32(1.0).to_le_bytes().to_vec(),
        );
    }

    let mut views = BTreeMap::new();
    for (k, (shape, bytes)) in &bag.tensors {
        views.insert(
            k.clone(),
            TensorView::new(Dtype::BF16, shape.clone(), bytes)?,
        );
    }
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))?;
    Ok(dir)
}
