//! Shared synthetic SafeTensors, GGUF, tokenizer, and stub checkpoint builders for
//! `tensa-server-builtins` integration tests.
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::Result;
use base64::Engine as _;
use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;

/// Deterministic LCG matrix generator in `[-scale, +scale]`.
pub fn det_f32_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<f32> {
    let n = rows * cols;
    let mut out = Vec::with_capacity(n);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
        out.push(bf16::from_f32(u * scale).to_f32());
    }
    out
}

/// Encodes FP32 values into little-endian BF16 bytes.
pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

/// Compact builder for synthetic SafeTensors checkpoints (BF16 and F32).
#[derive(Default)]
pub struct TensorBuilder {
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
}

impl TensorBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put_raw(
        &mut self,
        name: impl Into<String>,
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) {
        self.tensors.insert(name.into(), (dtype, shape, bytes));
    }

    pub fn put_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.put_raw(name, Dtype::BF16, shape, f32_to_bf16_bytes(vals));
    }

    pub fn put_bf16_ones(&mut self, name: impl Into<String>, len: usize) {
        self.put_bf16(name, vec![len], &vec![1.0_f32; len]);
    }

    pub fn put_bf16_zeros(&mut self, name: impl Into<String>, len: usize) {
        self.put_bf16(name, vec![len], &vec![0.0_f32; len]);
    }

    pub fn put_bf16_det(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        seed: u64,
        scale: f32,
    ) {
        let n: usize = shape.iter().product();
        let vals = det_f32_matrix(1, n, seed, scale);
        self.put_bf16(name, shape, &vals);
    }

    pub fn put_norm_bf16_det(&mut self, name: impl Into<String>, dim: usize, seed: u64) {
        let vals: Vec<f32> = det_f32_matrix(1, dim, seed, 0.05)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        self.put_bf16(name, vec![dim], &vals);
    }

    pub fn put_linear_bf16(
        &mut self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        seed: u64,
        scale: f32,
        bias_scale: Option<f32>,
    ) {
        self.put_bf16_det(
            format!("{prefix}.weight"),
            vec![out_dim, in_dim],
            seed,
            scale,
        );
        if let Some(bs) = bias_scale {
            self.put_bf16_det(format!("{prefix}.bias"), vec![out_dim], seed + 10_000, bs);
        }
    }

    pub fn put_linear_const_bf16(
        &mut self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        val: f32,
        with_bias: bool,
    ) {
        self.put_bf16(
            format!("{prefix}.weight"),
            vec![out_dim, in_dim],
            &vec![val; out_dim * in_dim],
        );
        if with_bias {
            self.put_bf16_zeros(format!("{prefix}.bias"), out_dim);
        }
    }

    pub fn put_swiglu_bf16(&mut self, prefix: &str, dim: usize, mid: usize, seed: u64, scale: f32) {
        self.put_linear_bf16(&format!("{prefix}.gate_proj"), mid, dim, seed, scale, None);
        self.put_linear_bf16(
            &format!("{prefix}.up_proj"),
            mid,
            dim,
            seed + 1,
            scale,
            None,
        );
        self.put_linear_bf16(
            &format!("{prefix}.down_proj"),
            dim,
            mid,
            seed + 2,
            scale,
            None,
        );
    }

    pub fn put_f32_det(
        &mut self,
        seed: &mut u64,
        name: impl Into<String>,
        shape: Vec<usize>,
        scale: f32,
        bias_one: bool,
    ) {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 4);
        for _ in 0..n {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((*seed >> 40) as f32) / ((1_u32 << 24) as f32);
            let v = (u * 2.0 - 1.0) * scale + if bias_one { 1.0 } else { 0.0 };
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.put_raw(name, Dtype::F32, shape, bytes);
    }

    pub fn put_f32_wb(
        &mut self,
        seed: &mut u64,
        prefix: &str,
        w_shape: Vec<usize>,
        w_scale: f32,
        w_bias_one: bool,
        b_scale: f32,
    ) {
        let out_c = w_shape[0];
        self.put_f32_det(
            seed,
            format!("{prefix}.weight"),
            w_shape,
            w_scale,
            w_bias_one,
        );
        self.put_f32_det(seed, format!("{prefix}.bias"), vec![out_c], b_scale, false);
    }

    pub fn write_to(&self, path: &Path) -> Result<()> {
        let views: Vec<(&str, TensorView<'_>)> = self
            .tensors
            .iter()
            .map(|(k, (dt, shape, bytes))| {
                (
                    k.as_str(),
                    TensorView::new(*dt, shape.clone(), bytes.as_slice()).expect("tensor view"),
                )
            })
            .collect();
        fs::write(path, safetensors::serialize(views, None)?)?;
        Ok(())
    }
}

/// Writes a synthetic WordLevel `tokenizer.json` with `vocab_size` tokens and `<|eos|>` at
/// `vocab_size - 1`.
pub fn write_wordlevel_tokenizer(
    dir: &Path,
    vocab_size: usize,
    fixed_tokens: &[(&str, usize)],
    unk_token: &str,
) -> Result<()> {
    let mut vocab = serde_json::Map::new();
    let mut max_fixed = 0_usize;
    for &(tok, id) in fixed_tokens {
        vocab.insert(tok.to_owned(), json!(id));
        max_fixed = max_fixed.max(id + 1);
    }
    for id in max_fixed..vocab_size.saturating_sub(1) {
        vocab.insert(format!("tok{id}"), json!(id));
    }
    vocab.insert("<|eos|>".to_owned(), json!(vocab_size - 1));

    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [{
            "id": vocab_size - 1,
            "content": "<|eos|>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": unk_token
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok_json)?,
    )?;
    Ok(())
}

/// Writes a minimal valid GGUF v3 header containing only `general.architecture = arch`.
pub fn build_minimal_gguf(arch: &str) -> Vec<u8> {
    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&0_u64.to_le_bytes());
    out.extend_from_slice(&1_u64.to_le_bytes());
    push_str(&mut out, "general.architecture");
    out.extend_from_slice(&8_u32.to_le_bytes());
    push_str(&mut out, arch);
    out.resize(out.len().div_ceil(32) * 32, 0);
    out
}

/// Creates a stub Hugging Face checkpoint directory (`config.json`, `tokenizer.json`,
/// `model.safetensors`) for offline plugin detection tests.
pub fn write_stub_hf_checkpoint(dir: &Path, config_json: &str) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), config_json)?;
    fs::write(dir.join("tokenizer.json"), "{}")?;
    fs::write(dir.join("model.safetensors"), b"stub")?;
    Ok(())
}

/// Decodes a base64-encoded PNG string into an RGB image.
pub fn decode_b64_png_rgb(b64: &str) -> image::RgbImage {
    let png = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("decode base64");
    image::load_from_memory(&png).expect("valid png").to_rgb8()
}

fn put_qkv_o(
    tb: &mut TensorBuilder,
    p: &str,
    q_dim: usize,
    kv_dim: usize,
    h: usize,
    s: u64,
    scale: f32,
) {
    for (i, (proj, o, d)) in [
        ("q_proj", q_dim, h),
        ("k_proj", kv_dim, h),
        ("v_proj", kv_dim, h),
        ("o_proj", h, q_dim),
    ]
    .into_iter()
    .enumerate()
    {
        tb.put_linear_bf16(
            &format!("{p}.self_attn.{proj}"),
            o,
            d,
            s + i as u64,
            scale,
            None,
        );
    }
}

/// Writes a synthetic 2-layer Qwen3 (per-head QK-norm) HuggingFace checkpoint directory
/// (`config.json`, `model.safetensors`, `tokenizer.json`) for Trainer / CausalLmService tests.
pub fn write_synthetic_qwen3_checkpoint(dir: &Path, seed: u64) {
    const VOCAB: usize = 64;
    const HIDDEN: usize = 64;
    const INTER: usize = 128;
    const HEAD_DIM: usize = 16;
    let cfg = json!({
        "model_type": "qwen3", "vocab_size": VOCAB, "hidden_size": HIDDEN,
        "intermediate_size": INTER, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": HEAD_DIM, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "tie_word_embeddings": false, "eos_token_id": 2
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

    let mut vocab = serde_json::Map::with_capacity(VOCAB);
    for i in 0..VOCAB {
        let tok = match i {
            0 => "<pad>".into(),
            1 => "<bos>".into(),
            2 => "<eos>".into(),
            _ => format!("t{i}"),
        };
        vocab.insert(tok, json!(i));
    }
    let tok_json = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null, "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<pad>" }
    });
    fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();

    let mut tb = TensorBuilder::new();
    tb.put_bf16_det("model.embed_tokens.weight", vec![VOCAB, HIDDEN], seed, 0.18);
    tb.put_bf16_det("lm_head.weight", vec![VOCAB, HIDDEN], seed + 1, 0.18);
    tb.put_norm_bf16_det("model.norm.weight", HIDDEN, seed + 2);
    for l in 0..2_u64 {
        let (p, s) = (format!("model.layers.{l}"), seed + 100 + l * 30);
        tb.put_norm_bf16_det(format!("{p}.input_layernorm.weight"), HIDDEN, s);
        tb.put_norm_bf16_det(
            format!("{p}.post_attention_layernorm.weight"),
            HIDDEN,
            s + 1,
        );
        put_qkv_o(&mut tb, &p, 4 * HEAD_DIM, 2 * HEAD_DIM, HIDDEN, s + 2, 0.12);
        tb.put_norm_bf16_det(format!("{p}.self_attn.q_norm.weight"), HEAD_DIM, s + 6);
        tb.put_norm_bf16_det(format!("{p}.self_attn.k_norm.weight"), HEAD_DIM, s + 7);
        tb.put_swiglu_bf16(&format!("{p}.mlp"), HIDDEN, INTER, s + 8, 0.12);
    }
    tb.write_to(&dir.join("model.safetensors")).unwrap();
}

/// Writes a synthetic tiny 2-layer EmbeddingGemma2 checkpoint (with optional SigLIP vision tower).
pub fn write_tiny_embed_checkpoint(dir: &Path, with_vision: bool) {
    const VOCAB: usize = 64;
    const HIDDEN: usize = 128;
    const DIM: usize = 256;
    const INTER: usize = 256;
    const PLE: usize = 64;

    let mut cfg = json!({
        "model_type": "embedding_gemma2", "boi_token_id": 50, "image_token_id": 51,
        "eoi_token_id": 52, "vision_soft_tokens_per_image": 16,
        "text_config": {
            "model_type": "embedding_gemma2_text", "hidden_size": HIDDEN, "embedding_dim": DIM,
            "intermediate_size": INTER, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 128, "hidden_size_per_layer_input": PLE,
            "sliding_window": 4, "vocab_size": VOCAB, "max_position_embeddings": 8192,
            "rms_norm_eps": 1e-6, "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1,
            "layer_types": ["sliding_attention", "full_attention"],
            "per_layer_config": { "01": { "head_dim": 256, "num_key_value_heads": 1 } }
        }
    });
    if with_vision {
        cfg["vision_config"] = json!({
            "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
            "patch_size": 16, "pooling_kernel_size": 2, "position_embedding_size": 64,
            "default_output_length": 16, "rms_norm_eps": 1e-6,
            "use_clipped_linears": false, "standardize": false
        });
    }
    fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");

    let mut vocab = serde_json::Map::new();
    let words = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "hello",
        "world",
        "apple",
        "orange",
        "costco",
        "receipt",
        "milk",
        "invoice",
        "task:",
        "search",
        "result",
        "|",
        "query:",
        "title:",
        "none",
        "text:",
        "sentence",
        "similarity",
        "photo",
        "red",
        "blue",
        "rust",
        "server",
        "one",
        "two",
        "three",
        "four",
    ];
    for (i, w) in words.iter().enumerate() {
        vocab.insert((*w).to_owned(), json!(i));
    }
    for i in words.len()..VOCAB {
        vocab.insert(format!("w_{i}"), json!(i));
    }
    let seq_tpl = json!([
        { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
        { "Sequence": { "id": "A", "type_id": 0 } },
        { "SpecialToken": { "id": "<eos>", "type_id": 0 } }
    ]);
    let added: Vec<_> = [(0, "<pad>"), (1, "<eos>"), (2, "<bos>")]
        .into_iter()
        .map(|(id, c)| {
            json!({
                "id": id, "content": c, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": true
            })
        })
        .collect();
    let tok_json = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": {
            "type": "TemplateProcessing", "single": seq_tpl, "pair": seq_tpl,
            "special_tokens": {
                "<bos>": { "id": "<bos>", "ids": [2], "tokens": ["<bos>"] },
                "<eos>": { "id": "<eos>", "ids": [1], "tokens": ["<eos>"] }
            }
        },
        "decoder": null, "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });
    fs::write(dir.join("tokenizer.json"), tok_json.to_string()).expect("write tokenizer.json");

    let pfx = "model.language_model";
    let mut tb = TensorBuilder::new();
    tb.put_bf16_det(
        format!("{pfx}.embed_tokens.weight"),
        vec![VOCAB, HIDDEN],
        11,
        0.15,
    );
    tb.put_bf16_det(
        format!("{pfx}.ple.per_layer_model_projection.weight"),
        vec![2 * PLE, HIDDEN],
        12,
        0.08,
    );
    tb.put_bf16_ones(format!("{pfx}.ple.per_layer_projection_norm.weight"), PLE);
    tb.put_bf16_ones(format!("{pfx}.norm.weight"), HIDDEN);
    tb.put_bf16_det(
        format!("{pfx}.embedding_projection.weight"),
        vec![DIM, HIDDEN],
        13,
        0.08,
    );

    for l in 0..2 {
        let lp = format!("{pfx}.layers.{l}");
        let (hd, kvh) = if l == 0 { (128, 2) } else { (256, 1) };
        let s = 100 + (l as u64) * 30;
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "ple_block.post_per_layer_input_norm",
        ] {
            tb.put_bf16_ones(format!("{lp}.{norm}.weight"), HIDDEN);
        }
        put_qkv_o(&mut tb, &lp, 2 * hd, kvh * hd, HIDDEN, s + 1, 0.05);
        tb.put_bf16_ones(format!("{lp}.self_attn.q_norm.weight"), hd);
        tb.put_bf16_ones(format!("{lp}.self_attn.k_norm.weight"), hd);
        tb.put_swiglu_bf16(&format!("{lp}.mlp"), HIDDEN, INTER, s + 5, 0.05);
        tb.put_linear_bf16(
            &format!("{lp}.ple_block.per_layer_input_gate"),
            PLE,
            HIDDEN,
            s + 8,
            0.05,
            None,
        );
        tb.put_linear_bf16(
            &format!("{lp}.ple_block.per_layer_projection"),
            HIDDEN,
            PLE,
            s + 9,
            0.05,
            None,
        );
    }

    if with_vision {
        let vp = "model.vision_tower";
        tb.put_bf16_det(
            format!("{vp}.patch_embedder.input_proj.weight"),
            vec![128, 768],
            501,
            0.05,
        );
        tb.put_bf16_det(
            format!("{vp}.patch_embedder.position_embedding_table"),
            vec![2, 64, 128],
            502,
            0.02,
        );
        tb.put_bf16_det(
            "model.embed_vision.embedding_projection.weight",
            vec![HIDDEN, 128],
            503,
            0.08,
        );
        let lp = format!("{vp}.encoder.layers.0");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            tb.put_bf16_ones(format!("{lp}.{norm}.weight"), 128);
        }
        put_qkv_o(&mut tb, &lp, 128, 128, 128, 511, 0.05);
        tb.put_bf16_ones(format!("{lp}.self_attn.q_norm.weight"), 64);
        tb.put_bf16_ones(format!("{lp}.self_attn.k_norm.weight"), 64);
        tb.put_swiglu_bf16(&format!("{lp}.mlp"), 128, 256, 515, 0.05);
    }
    tb.write_to(&dir.join("model.safetensors"))
        .expect("write model.safetensors");
}
