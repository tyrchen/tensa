#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;

pub const VOCAB_SIZE: usize = 64;
pub const HIDDEN_SIZE: usize = 128;
pub const EMBED_DIM: usize = 256;
pub const INTER_SIZE: usize = 256;
pub const SL_HEAD_DIM: usize = 128;
pub const FL_HEAD_DIM: usize = 256;
pub const N_HEADS: usize = 2;
pub const SL_KV_HEADS: usize = 2;
pub const FL_KV_HEADS: usize = 1;
pub const BOI_ID: u32 = 50;
pub const IMG_ID: u32 = 51;
pub const EOI_ID: u32 = 52;

pub const VIS_HIDDEN: usize = 128;
pub const VIS_INTER: usize = 256;
pub const VIS_HEADS: usize = 2;
pub const VIS_HEAD_DIM: usize = 64;
pub const VIS_PATCH: usize = 16;
pub const VIS_POOL: usize = 2;
pub const VIS_POS_LEN: usize = 64;

#[derive(Clone, Copy)]
pub struct SyntheticSpec {
    pub ple_dim: usize,
    pub with_vision: bool,
    pub unprefixed_text: bool,
    pub layer_scalar: Option<f32>,
    pub layer_seed_base: u64,
    pub layer_seed_stride: u64,
}

impl Default for SyntheticSpec {
    fn default() -> Self {
        Self {
            ple_dim: 64,
            with_vision: false,
            unprefixed_text: false,
            layer_scalar: None,
            layer_seed_base: 200,
            layer_seed_stride: 50,
        }
    }
}

pub fn det_bf16_tensor(seed: u64, len: usize, scale: f32) -> Vec<u8> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
        out.extend_from_slice(&bf16::from_f32(u * scale).to_le_bytes());
    }
    out
}

pub fn const_bf16_tensor(val: f32, len: usize) -> Vec<u8> {
    let bits = bf16::from_f32(val).to_le_bytes();
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&bits);
    }
    out
}

pub fn build_synthetic_tokenizer_json() -> String {
    let base_tokens = [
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
        "blood",
        "pressure",
        "task:",
        "search",
        "result",
        "|",
        "query:",
        "title:",
        "none",
        "text:",
        "cat",
        "dog",
        "rust",
        "metal",
        "gpu",
        "kernel",
        "matrix",
        "vector",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "invoice",
        "report",
        "paper",
        "red",
        "blue",
        "image",
        "photo",
        "你好",
        "世界",
        "测试",
        "小票",
        "牛奶",
        "苹果",
        "one",
        "two",
        "three",
        "four",
        "<|image>",
        "<|image|>",
        "<image|>",
    ];
    let mut vocab = serde_json::Map::new();
    for (i, tok) in base_tokens.iter().enumerate() {
        vocab.insert((*tok).to_owned(), json!(i));
    }
    for i in base_tokens.len()..VOCAB_SIZE {
        vocab.insert(format!("tok_{i}"), json!(i));
    }
    let seq_tpl = json!([
        { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
        { "Sequence": { "id": "A", "type_id": 0 } },
        { "SpecialToken": { "id": "<eos>", "type_id": 0 } }
    ]);
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": seq_tpl,
            "pair": seq_tpl,
            "special_tokens": {
                "<bos>": { "id": "<bos>", "ids": [2], "tokens": ["<bos>"] },
                "<eos>": { "id": "<eos>", "ids": [1], "tokens": ["<eos>"] }
            }
        },
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    })
    .to_string()
}

struct TensorBag(BTreeMap<String, (Vec<usize>, Vec<u8>)>);

impl TensorBag {
    fn new() -> Self {
        Self(BTreeMap::new())
    }

    fn det(&mut self, name: impl Into<String>, shape: Vec<usize>, seed: u64, scale: f32) {
        let len: usize = shape.iter().product();
        self.0
            .insert(name.into(), (shape, det_bf16_tensor(seed, len, scale)));
    }

    fn ones(&mut self, name: impl Into<String>, len: usize) {
        self.constant(name, vec![len], 1.0);
    }

    fn constant(&mut self, name: impl Into<String>, shape: Vec<usize>, val: f32) {
        let len: usize = shape.iter().product();
        self.0
            .insert(name.into(), (shape, const_bf16_tensor(val, len)));
    }

    fn write_safetensors(&self, path: &Path) {
        let views: Vec<(String, TensorView<'_>)> = self
            .0
            .iter()
            .map(|(k, (shape, data))| {
                let tv = TensorView::new(Dtype::BF16, shape.clone(), data.as_slice())
                    .expect("tensor view");
                (k.clone(), tv)
            })
            .collect();
        let bytes = safetensors::serialize(views, None).expect("serialize safetensors");
        std::fs::write(path, bytes).expect("write model.safetensors");
    }
}

struct BlockDims {
    hidden: usize,
    inter: usize,
    q_dim: usize,
    kv_dim: usize,
    hd: usize,
}

impl TensorBag {
    fn add_transformer_block(&mut self, lp: &str, d: BlockDims, seed: u64) {
        self.ones(format!("{lp}.input_layernorm.weight"), d.hidden);
        self.det(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![d.q_dim, d.hidden],
            seed + 1,
            0.05,
        );
        self.det(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![d.kv_dim, d.hidden],
            seed + 2,
            0.05,
        );
        self.det(
            format!("{lp}.self_attn.v_proj.weight"),
            vec![d.kv_dim, d.hidden],
            seed + 3,
            0.05,
        );
        self.det(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![d.hidden, d.q_dim],
            seed + 4,
            0.05,
        );
        self.ones(format!("{lp}.self_attn.q_norm.weight"), d.hd);
        self.ones(format!("{lp}.self_attn.k_norm.weight"), d.hd);
        self.ones(format!("{lp}.post_attention_layernorm.weight"), d.hidden);
        self.ones(format!("{lp}.pre_feedforward_layernorm.weight"), d.hidden);
        self.det(
            format!("{lp}.mlp.gate_proj.weight"),
            vec![d.inter, d.hidden],
            seed + 5,
            0.05,
        );
        self.det(
            format!("{lp}.mlp.up_proj.weight"),
            vec![d.inter, d.hidden],
            seed + 6,
            0.05,
        );
        self.det(
            format!("{lp}.mlp.down_proj.weight"),
            vec![d.hidden, d.inter],
            seed + 7,
            0.05,
        );
        self.ones(format!("{lp}.post_feedforward_layernorm.weight"), d.hidden);
    }
}

pub fn write_synthetic_checkpoint(dir: &Path, spec: SyntheticSpec) {
    let mut cfg = json!({
        "model_type": "embedding_gemma2",
        "boi_token_id": BOI_ID,
        "image_token_id": IMG_ID,
        "eoi_token_id": EOI_ID,
        "vision_soft_tokens_per_image": 16,
        "text_config": {
            "model_type": "embedding_gemma2_text",
            "hidden_size": HIDDEN_SIZE,
            "embedding_dim": EMBED_DIM,
            "intermediate_size": INTER_SIZE,
            "num_hidden_layers": 2,
            "num_attention_heads": N_HEADS,
            "num_key_value_heads": SL_KV_HEADS,
            "head_dim": SL_HEAD_DIM,
            "hidden_size_per_layer_input": spec.ple_dim,
            "sliding_window": 4,
            "vocab_size": VOCAB_SIZE,
            "max_position_embeddings": 8192,
            "rms_norm_eps": 1e-6,
            "pad_token_id": 0,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "layer_types": ["sliding_attention", "full_attention"],
            "per_layer_config": {
                "01": { "head_dim": FL_HEAD_DIM, "num_key_value_heads": FL_KV_HEADS }
            }
        }
    });
    if spec.with_vision {
        cfg["vision_config"] = json!({
            "hidden_size": VIS_HIDDEN,
            "intermediate_size": VIS_INTER,
            "num_hidden_layers": 1,
            "num_attention_heads": VIS_HEADS,
            "num_key_value_heads": VIS_HEADS,
            "head_dim": VIS_HEAD_DIM,
            "patch_size": VIS_PATCH,
            "pooling_kernel_size": VIS_POOL,
            "position_embedding_size": VIS_POS_LEN,
            "default_output_length": 16,
            "rms_norm_eps": 1e-6,
            "use_clipped_linears": false,
            "standardize": false
        });
    }
    std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");
    std::fs::write(dir.join("tokenizer.json"), build_synthetic_tokenizer_json())
        .expect("write tokenizer.json");

    let pfx = if spec.unprefixed_text {
        "language_model"
    } else {
        "model.language_model"
    };
    let ple_alloc = spec.ple_dim.max(1);
    let mut bag = TensorBag::new();

    bag.det(
        format!("{pfx}.embed_tokens.weight"),
        vec![VOCAB_SIZE, HIDDEN_SIZE],
        101,
        0.15,
    );
    bag.det(
        format!("{pfx}.ple.per_layer_model_projection.weight"),
        vec![2 * ple_alloc, HIDDEN_SIZE],
        102,
        0.08,
    );
    bag.ones(
        format!("{pfx}.ple.per_layer_projection_norm.weight"),
        ple_alloc,
    );
    bag.ones(format!("{pfx}.norm.weight"), HIDDEN_SIZE);
    bag.det(
        format!("{pfx}.embedding_projection.weight"),
        vec![EMBED_DIM, HIDDEN_SIZE],
        103,
        0.08,
    );

    for l in 0..2 {
        let lp = format!("{pfx}.layers.{l}");
        let (hd, kvh) = if l == 0 {
            (SL_HEAD_DIM, SL_KV_HEADS)
        } else {
            (FL_HEAD_DIM, FL_KV_HEADS)
        };
        let seed = spec.layer_seed_base + (l as u64) * spec.layer_seed_stride;
        bag.add_transformer_block(
            &lp,
            BlockDims {
                hidden: HIDDEN_SIZE,
                inter: INTER_SIZE,
                q_dim: N_HEADS * hd,
                kv_dim: kvh * hd,
                hd,
            },
            seed,
        );
        bag.det(
            format!("{lp}.ple_block.per_layer_input_gate.weight"),
            vec![ple_alloc, HIDDEN_SIZE],
            seed + 8,
            0.05,
        );
        bag.det(
            format!("{lp}.ple_block.per_layer_projection.weight"),
            vec![HIDDEN_SIZE, ple_alloc],
            seed + 9,
            0.05,
        );
        bag.ones(
            format!("{lp}.ple_block.post_per_layer_input_norm.weight"),
            HIDDEN_SIZE,
        );
        if let Some(sc) = spec.layer_scalar {
            bag.constant(format!("{lp}.layer_scalar"), vec![1], sc);
        }
    }

    if spec.with_vision {
        let vpfx = "model.vision_tower";
        let patch_dim = VIS_PATCH * VIS_PATCH * 3;
        let vq_dim = VIS_HEADS * VIS_HEAD_DIM;
        bag.det(
            format!("{vpfx}.patch_embedder.input_proj.weight"),
            vec![VIS_HIDDEN, patch_dim],
            501,
            0.05,
        );
        bag.det(
            format!("{vpfx}.patch_embedder.position_embedding_table"),
            vec![2, VIS_POS_LEN, VIS_HIDDEN],
            502,
            0.02,
        );
        bag.det(
            "model.embed_vision.embedding_projection.weight",
            vec![HIDDEN_SIZE, VIS_HIDDEN],
            503,
            0.08,
        );
        bag.add_transformer_block(
            &format!("{vpfx}.encoder.layers.0"),
            BlockDims {
                hidden: VIS_HIDDEN,
                inter: VIS_INTER,
                q_dim: vq_dim,
                kv_dim: vq_dim,
                hd: VIS_HEAD_DIM,
            },
            510,
        );
    }

    bag.write_safetensors(&dir.join("model.safetensors"));
}
