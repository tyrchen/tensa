//! Shared synthetic Gemma 4 checkpoint builder for backbone E2E tests (strict DRY).
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::path::Path;

use half::bf16;
use serde_json::json;
use tensa_gemma4_backbone::Gemma4ModelConfig;

fn pseudo_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            bf16::from_f32((u * 2.0 - 1.0) * scale)
        })
        .collect()
}

fn bf16_bytes(xs: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            name.to_owned(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    }
    let hb = serde_json::to_vec(&header).expect("header json");
    let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&payload);
    std::fs::write(path, out).expect("write safetensors");
}

/// Writes a valid synthetic BF16 Gemma 4 checkpoint into `dir` with `num_hidden_layers` layers
/// and `num_kv_shared_layers` trailing KV-shared layers (`0` or `2`).
pub fn write_synthetic_gemma4_dir(
    dir: &Path,
    num_hidden_layers: usize,
    num_kv_shared_layers: usize,
    sliding_window: usize,
) -> Gemma4ModelConfig {
    let mut layer_types = Vec::with_capacity(num_hidden_layers);
    for l in 0..num_hidden_layers {
        layer_types.push(if l % 2 == 0 {
            "sliding_attention"
        } else {
            "full_attention"
        });
    }
    let cfg_val = json!({
        "model_type": "gemma4",
        "eos_token_id": [1, 106],
        "text_config": {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "global_head_dim": 128,
            "sliding_window": sliding_window,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": num_kv_shared_layers,
            "vocab_size": 128,
            "vocab_size_per_layer_input": 128,
            "layer_types": layer_types
        }
    });
    let cfg = Gemma4ModelConfig::from_json_str(&cfg_val.to_string()).expect("config");
    std::fs::write(dir.join("config.json"), cfg_val.to_string()).expect("config.json");

    let mut vocab = serde_json::Map::new();
    for id in 0..cfg.text.vocab_size {
        vocab.insert(format!("t{id}"), json!(id));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
    });
    std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).expect("tokenizer.json");

    let tc = &cfg.text;
    let d = tc.hidden_size;
    let v = tc.vocab_size;
    let nh = tc.num_attention_heads;
    let first_shared = tc.first_kv_shared_layer();
    let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_bf16 = |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                     name: String,
                     shape: Vec<usize>,
                     seed: u64,
                     scale: f32| {
        let elems: usize = shape.iter().product();
        out.push((
            name,
            "BF16".to_owned(),
            shape,
            bf16_bytes(&pseudo_bf16(elems, seed, scale)),
        ));
    };
    let push_ones =
        |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, len: usize| {
            out.push((
                name,
                "BF16".to_owned(),
                vec![len],
                bf16_bytes(&vec![bf16::ONE; len]),
            ));
        };

    push_bf16(
        &mut owned,
        "model.language_model.embed_tokens.weight".into(),
        vec![v, d],
        1,
        0.2,
    );
    push_ones(&mut owned, "model.language_model.norm.weight".into(), d);

    for l in 0..tc.num_hidden_layers {
        let lp = format!("model.language_model.layers.{l}");
        let (hd, kvh, _) = tc.layer_attn_dims(l);
        let inter = tc.layer_intermediate_size(l);
        let s = (l as u64 + 1) * 100;
        push_ones(&mut owned, format!("{lp}.input_layernorm.weight"), d);
        push_ones(&mut owned, format!("{lp}.self_attn.q_norm.weight"), hd);
        push_bf16(
            &mut owned,
            format!("{lp}.self_attn.q_proj.weight"),
            vec![nh * hd, d],
            s + 1,
            0.15,
        );
        if l < first_shared {
            push_ones(&mut owned, format!("{lp}.self_attn.k_norm.weight"), hd);
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.k_proj.weight"),
                vec![kvh * hd, d],
                s + 2,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.v_proj.weight"),
                vec![kvh * hd, d],
                s + 3,
                0.15,
            );
        }
        push_bf16(
            &mut owned,
            format!("{lp}.self_attn.o_proj.weight"),
            vec![d, nh * hd],
            s + 4,
            0.15,
        );
        push_ones(
            &mut owned,
            format!("{lp}.post_attention_layernorm.weight"),
            d,
        );
        push_ones(
            &mut owned,
            format!("{lp}.pre_feedforward_layernorm.weight"),
            d,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, d],
            s + 5,
            0.15,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, d],
            s + 6,
            0.15,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.mlp.down_proj.weight"),
            vec![d, inter],
            s + 7,
            0.15,
        );
        push_ones(
            &mut owned,
            format!("{lp}.post_feedforward_layernorm.weight"),
            d,
        );
    }

    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
        .collect();
    write_safetensors_file(&dir.join("model.safetensors"), &refs);
    cfg
}

/// Convenience wrapper for the standard 2-layer non-shared synthetic Gemma 4 backbone.
pub fn write_tiny_backbone_dir(dir: &Path) -> Gemma4ModelConfig {
    write_synthetic_gemma4_dir(dir, 2, 0, 8)
}
