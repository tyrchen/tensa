//! Orthogonal end-to-end tests for [`PluginRegistry`] priority & offline detection of:
//! - Declarative Blueprint LM (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `mixtral`,
//!   `glm4`, `chatglm`, `gemma2`, `gemma3`, and GGUF architectures)
//! - Bi-Encoder Embeddings (`BAAI/bge-m3`, `xlm-roberta`, `bert`, `modernbert`) -> `POST
//!   /v1/embeddings`
//! - Cross-Encoder Rerankers (`BAAI/bge-reranker-v2-m3`, `*ForSequenceClassification`,
//!   `classifier.out_proj.weight`) -> `POST /v1/rerank`
//!
//! Also verifies zero regression for specialized flagship families (`qwen4`, `gemma4`, `mla-lm`,
//! `z-image`, `qwen3-embedding`, `qwen3-reranker`).
#![cfg(all(feature = "blueprint", feature = "embed", feature = "rerank"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use anyhow::{Context, Result};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use serde_json::{Value, json};
use tensa_runtime::{
    ArtifactStore, JobManager, MemoryDriver, ModelCapability, ModelManager, RuntimeConfig,
};
use tensa_server::{
    TensaServerState,
    host::{ModelDiscovery as _, TensaHost},
};
use tensa_server_builtins::{
    EncoderCheckpointKind, PluginRegisterCtx, TensaServerStateExt as _,
    blueprint_lm::{
        BlueprintLmAppState, BlueprintLmEngine, BlueprintLmExecutor, BlueprintLmMetrics,
        DEFAULT_BLUEPRINT_MAX_BODY_BYTES, DirectBlueprintLmExecutor,
    },
    build_platform_router, builtin_registry, detect_encoder_checkpoint,
    detect_encoder_checkpoint_with_hint, hf_cache, is_blueprint_lm_checkpoint,
};
use tower::ServiceExt;

#[derive(Debug)]
struct DummyDriver;

impl MemoryDriver for DummyDriver {
    fn device_name(&self) -> String {
        "test-blueprint-device".to_owned()
    }
    fn device_kind(&self) -> tensa_core::DeviceKind {
        tensa_core::DeviceKind::Cpu
    }
    fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
        None
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        32 * 1024 * 1024 * 1024
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
        drop_handle();
    }
}

fn det_f32_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<f32> {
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

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn write_safetensors_bf16(
    dir: &Path,
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<()> {
    let owned: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(k, (shape, vals))| (k.clone(), shape.clone(), f32_to_bf16_bytes(vals)))
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(k, shape, bytes)| {
            (
                k.as_str(),
                TensorView::new(StDtype::BF16, shape.clone(), bytes.as_slice()).expect("view"),
            )
        })
        .collect();
    fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize(views, None)?,
    )?;
    Ok(())
}

fn write_wordlevel_tokenizer(dir: &Path, vocab_size: usize) -> Result<()> {
    let mut vocab = serde_json::Map::new();
    let fixed = [
        ("<s>", 0_usize),
        ("<pad>", 1),
        ("</s>", 2),
        ("<unk>", 3),
        ("hello", 4),
        ("world", 5),
        ("rust", 6),
        ("gpu", 7),
        ("tensa", 8),
        ("search", 9),
        ("engine", 10),
        ("User:", 11),
        ("Assistant:", 12),
        ("System:", 13),
        ("query", 14),
        ("document", 15),
    ];
    for (tok, id) in fixed {
        vocab.insert(tok.to_owned(), json!(id));
    }
    for id in 16..vocab_size.saturating_sub(1) {
        vocab.insert(format!("tok{id}"), json!(id));
    }
    vocab.insert("<|eos|>".to_owned(), json!(vocab_size - 1));

    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {
                "id": vocab_size - 1,
                "content": "<|eos|>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }
        ],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok_json)?,
    )?;
    Ok(())
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn build_minimal_gguf(arch: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&0_u64.to_le_bytes());
    out.extend_from_slice(&1_u64.to_le_bytes());
    push_gguf_str(&mut out, "general.architecture");
    out.extend_from_slice(&8_u32.to_le_bytes());
    push_gguf_str(&mut out, arch);
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out
}

/// Writes a real, loadable tiny `qwen3_moe` checkpoint compatible with `BlueprintDecoderModel`.
fn write_synthetic_qwen3_moe_checkpoint(dir: &Path) -> Result<()> {
    let (v, d, nh, nkv, hd, e_cnt, top_k, moe_i, sh_i) = (64, 64, 2, 1, 32, 4, 2, 48, 32);
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let cfg = json!({
        "model_type": "qwen3_moe",
        "vocab_size": v,
        "hidden_size": d,
        "intermediate_size": moe_i,
        "moe_intermediate_size": moe_i,
        "shared_expert_intermediate_size": sh_i,
        "num_hidden_layers": 1,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "num_experts": e_cnt,
        "num_experts_per_tok": top_k,
        "norm_topk_prob": true,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": false,
        "eos_token_id": [v - 1]
    });
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    write_wordlevel_tokenizer(dir, v)?;

    let mut t = BTreeMap::new();
    let mut put = |k: &str, s: Vec<usize>, vals: Vec<f32>| {
        t.insert(k.to_owned(), (s, vals));
    };
    put(
        "model.embed_tokens.weight",
        vec![v, d],
        det_f32_matrix(v, d, 1, 0.15),
    );
    put(
        "model.layers.0.input_layernorm.weight",
        vec![d],
        vec![1.0; d],
    );
    put(
        "model.layers.0.self_attn.q_proj.weight",
        vec![q_dim, d],
        det_f32_matrix(q_dim, d, 2, 0.1),
    );
    put(
        "model.layers.0.self_attn.k_proj.weight",
        vec![kv_dim, d],
        det_f32_matrix(kv_dim, d, 3, 0.1),
    );
    put(
        "model.layers.0.self_attn.v_proj.weight",
        vec![kv_dim, d],
        det_f32_matrix(kv_dim, d, 4, 0.1),
    );
    put(
        "model.layers.0.self_attn.o_proj.weight",
        vec![d, q_dim],
        det_f32_matrix(d, q_dim, 5, 0.1),
    );
    put(
        "model.layers.0.self_attn.q_norm.weight",
        vec![hd],
        vec![1.0; hd],
    );
    put(
        "model.layers.0.self_attn.k_norm.weight",
        vec![hd],
        vec![1.0; hd],
    );
    put(
        "model.layers.0.post_attention_layernorm.weight",
        vec![d],
        vec![1.0; d],
    );
    put(
        "model.layers.0.mlp.gate.weight",
        vec![e_cnt, d],
        det_f32_matrix(e_cnt, d, 6, 0.2),
    );
    for ex in 0..e_cnt {
        put(
            &format!("model.layers.0.mlp.experts.{ex}.gate_proj.weight"),
            vec![moe_i, d],
            det_f32_matrix(moe_i, d, 20 + ex as u64 * 3, 0.1),
        );
        put(
            &format!("model.layers.0.mlp.experts.{ex}.up_proj.weight"),
            vec![moe_i, d],
            det_f32_matrix(moe_i, d, 21 + ex as u64 * 3, 0.1),
        );
        put(
            &format!("model.layers.0.mlp.experts.{ex}.down_proj.weight"),
            vec![d, moe_i],
            det_f32_matrix(d, moe_i, 22 + ex as u64 * 3, 0.1),
        );
    }
    put(
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        vec![sh_i, d],
        det_f32_matrix(sh_i, d, 50, 0.1),
    );
    put(
        "model.layers.0.mlp.shared_expert.up_proj.weight",
        vec![sh_i, d],
        det_f32_matrix(sh_i, d, 51, 0.1),
    );
    put(
        "model.layers.0.mlp.shared_expert.down_proj.weight",
        vec![d, sh_i],
        det_f32_matrix(d, sh_i, 52, 0.1),
    );
    put("model.norm.weight", vec![d], vec![1.0; d]);
    put("lm_head.weight", vec![v, d], det_f32_matrix(v, d, 60, 0.15));
    write_safetensors_bf16(dir, &t)
}

/// Writes a real, loadable tiny `xlm-roberta` checkpoint (`BAAI/bge-m3` when `with_classifier`
/// is `false`, or `BAAI/bge-reranker-v2-m3` when `with_classifier` is `true`).
fn write_synthetic_xlmr_checkpoint(dir: &Path, with_classifier: bool) -> Result<()> {
    let (v, h, heads, inter, max_pos) = (64, 32, 2, 48, 64);
    let arch = if with_classifier {
        vec!["XLMRobertaForSequenceClassification"]
    } else {
        vec!["XLMRobertaModel"]
    };
    let cfg = json!({
        "model_type": "xlm-roberta",
        "architectures": arch,
        "vocab_size": v,
        "hidden_size": h,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "intermediate_size": inter,
        "max_position_embeddings": max_pos,
        "type_vocab_size": 1,
        "pad_token_id": 1,
        "layer_norm_eps": 1e-5,
        "num_labels": 1
    });
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    write_wordlevel_tokenizer(dir, v)?;

    let mut t = BTreeMap::new();
    let mut put = |k: &str, s: Vec<usize>, vals: Vec<f32>| {
        t.insert(k.to_owned(), (s, vals));
    };
    put(
        "embeddings.word_embeddings.weight",
        vec![v, h],
        det_f32_matrix(v, h, 100, 0.2),
    );
    put(
        "embeddings.position_embeddings.weight",
        vec![max_pos, h],
        det_f32_matrix(max_pos, h, 101, 0.1),
    );
    put(
        "embeddings.token_type_embeddings.weight",
        vec![1, h],
        det_f32_matrix(1, h, 102, 0.05),
    );
    put("embeddings.LayerNorm.weight", vec![h], vec![1.0; h]);
    put("embeddings.LayerNorm.bias", vec![h], vec![0.0; h]);
    put(
        "encoder.layer.0.attention.self.query.weight",
        vec![h, h],
        det_f32_matrix(h, h, 103, 0.15),
    );
    put(
        "encoder.layer.0.attention.self.query.bias",
        vec![h],
        det_f32_matrix(1, h, 104, 0.02),
    );
    put(
        "encoder.layer.0.attention.self.key.weight",
        vec![h, h],
        det_f32_matrix(h, h, 105, 0.15),
    );
    put(
        "encoder.layer.0.attention.self.key.bias",
        vec![h],
        det_f32_matrix(1, h, 106, 0.02),
    );
    put(
        "encoder.layer.0.attention.self.value.weight",
        vec![h, h],
        det_f32_matrix(h, h, 107, 0.15),
    );
    put(
        "encoder.layer.0.attention.self.value.bias",
        vec![h],
        det_f32_matrix(1, h, 108, 0.02),
    );
    put(
        "encoder.layer.0.attention.output.dense.weight",
        vec![h, h],
        det_f32_matrix(h, h, 109, 0.15),
    );
    put(
        "encoder.layer.0.attention.output.dense.bias",
        vec![h],
        det_f32_matrix(1, h, 110, 0.02),
    );
    put(
        "encoder.layer.0.attention.output.LayerNorm.weight",
        vec![h],
        vec![1.0; h],
    );
    put(
        "encoder.layer.0.attention.output.LayerNorm.bias",
        vec![h],
        vec![0.0; h],
    );
    put(
        "encoder.layer.0.intermediate.dense.weight",
        vec![inter, h],
        det_f32_matrix(inter, h, 111, 0.15),
    );
    put(
        "encoder.layer.0.intermediate.dense.bias",
        vec![inter],
        det_f32_matrix(1, inter, 112, 0.02),
    );
    put(
        "encoder.layer.0.output.dense.weight",
        vec![h, inter],
        det_f32_matrix(h, inter, 113, 0.15),
    );
    put(
        "encoder.layer.0.output.dense.bias",
        vec![h],
        det_f32_matrix(1, h, 114, 0.02),
    );
    put(
        "encoder.layer.0.output.LayerNorm.weight",
        vec![h],
        vec![1.0; h],
    );
    put(
        "encoder.layer.0.output.LayerNorm.bias",
        vec![h],
        vec![0.0; h],
    );
    if with_classifier {
        put(
            "classifier.dense.weight",
            vec![h, h],
            det_f32_matrix(h, h, 120, 0.15),
        );
        put(
            "classifier.dense.bias",
            vec![h],
            det_f32_matrix(1, h, 121, 0.03),
        );
        put(
            "classifier.out_proj.weight",
            vec![1, h],
            det_f32_matrix(1, h, 122, 0.25),
        );
        put("classifier.out_proj.bias", vec![1], vec![0.1]);
    }
    write_safetensors_bf16(dir, &t)
}

#[test]
fn plugin_registry_detects_blueprint_bi_encoder_cross_encoder_and_preserves_priorities()
-> Result<()> {
    let registry = builtin_registry();
    let bp_plugin = registry
        .find_by_family("blueprint-lm")
        .context("blueprint-lm plugin must be registered")?;
    assert_eq!(bp_plugin.capabilities(), &[ModelCapability::Chat]);

    let bi_plugin = registry
        .find_by_family("bi-encoder")
        .context("bi-encoder plugin must be registered")?;
    assert_eq!(bi_plugin.capabilities(), &[ModelCapability::Embed]);

    let rr_plugin = registry
        .find_by_family("cross-encoder-rerank")
        .context("cross-encoder-rerank plugin must be registered")?;
    assert_eq!(rr_plugin.capabilities(), &[ModelCapability::Embed]);

    // Verify priority ordering across all families.
    let slugs: Vec<&str> = registry.plugins().iter().map(|p| p.family_id()).collect();
    let idx = |s: &str| {
        slugs
            .iter()
            .position(|&x| x == s)
            .unwrap_or_else(|| panic!("missing plugin `{s}`"))
    };
    assert!(idx("gemma4") < idx("blueprint-lm"));
    assert!(idx("qwen4") < idx("blueprint-lm"));
    assert!(idx("nemotron") < idx("blueprint-lm"));
    assert!(idx("mla-lm") < idx("blueprint-lm"));
    assert!(idx("qwen3-embedding") < idx("blueprint-lm"));
    assert!(idx("qwen3-reranker") < idx("blueprint-lm"));
    assert!(idx("cross-encoder-rerank") < idx("bi-encoder"));
    assert!(idx("bi-encoder") < idx("blueprint-lm"));
    assert!(idx("blueprint-lm") < idx("causal-lm"));
    assert!(idx("z-image") < idx("flux-schnell"));

    let tmp = tempfile::tempdir()?;

    // 1. Blueprint LM SafeTensors detection for all major families.
    for (repo_id, model_type) in [
        ("meta-llama--Llama-3.2-3B-Instruct", "llama"),
        ("mistralai--Mistral-7B-Instruct-v0.3", "mistral"),
        ("Qwen--Qwen2.5-7B-Instruct", "qwen2"),
        ("Qwen--Qwen3-8B", "qwen3"),
        ("Qwen--Qwen3-30B-A3B", "qwen3_moe"),
        ("mistralai--Mixtral-8x7B-Instruct-v0.1", "mixtral"),
        ("THUDM--glm-4-9b-chat", "glm4"),
        ("google--gemma-2-9b-it", "gemma2"),
        ("google--gemma-3-12b-it", "gemma3"),
    ] {
        let dir = tmp.path().join(repo_id);
        fs::create_dir_all(&dir)?;
        fs::write(
            dir.join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )?;
        fs::write(dir.join("tokenizer.json"), "{}")?;
        fs::write(dir.join("model.safetensors"), b"stub")?;
        assert!(is_blueprint_lm_checkpoint(&dir), "model_type={model_type}");

        let spec = registry
            .detect_with_hint("custom-lm", repo_id, &dir)
            .with_context(|| format!("expected blueprint-lm detection for {model_type}"))?;
        assert_eq!(spec.id(), Some("custom-lm"));
        assert_eq!(spec.family(), Some("blueprint-lm"));
        spec.validate()?;
    }

    // 2. Blueprint LM GGUF detection without config.json.
    for arch in ["llama", "mistral", "qwen3", "qwen3moe", "glm4"] {
        let dir = tmp.path().join(format!("gguf-{arch}"));
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("tokenizer.json"), "{}")?;
        fs::write(dir.join("model-q4.gguf"), build_minimal_gguf(arch))?;
        let spec = registry
            .detect(&format!("gguf-{arch}"), &dir)
            .with_context(|| format!("expected blueprint-lm GGUF detection for {arch}"))?;
        assert_eq!(spec.family(), Some("blueprint-lm"));
        spec.validate()?;
    }

    // 3. Bi-Encoder Embed detection (`bge-m3`, `bert`, `modernbert`).
    for (repo_id, model_type) in [
        ("BAAI--bge-m3", "xlm-roberta"),
        ("BAAI--bge-large-en-v1.5", "bert"),
        ("answerdotai--ModernBERT-base", "modernbert"),
    ] {
        let dir = tmp.path().join(repo_id);
        fs::create_dir_all(&dir)?;
        fs::write(
            dir.join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )?;
        fs::write(dir.join("tokenizer.json"), "{}")?;
        fs::write(dir.join("model.safetensors"), b"stub")?;
        assert_eq!(
            detect_encoder_checkpoint(repo_id, &dir),
            Some(EncoderCheckpointKind::BiEncoderEmbed)
        );
        let spec = registry
            .detect_with_hint("my-embed", repo_id, &dir)
            .with_context(|| format!("expected bi-encoder detection for {repo_id}"))?;
        assert_eq!(spec.id(), Some("my-embed"));
        assert_eq!(spec.family(), Some("bi-encoder"));
        spec.validate()?;
    }

    // 4. Cross-Encoder Rerank detection via: (a) `ForSequenceClassification` architecture (b)
    //    `reranker` id hint (`BAAI/bge-reranker-v2-m3`) (c) Header-only SafeTensors
    //    `classifier.out_proj.weight` inspection
    {
        let dir_arch = tmp.path().join("rerank-by-arch");
        fs::create_dir_all(&dir_arch)?;
        fs::write(
            dir_arch.join("config.json"),
            r#"{"model_type":"xlm-roberta","architectures":["XLMRobertaForSequenceClassification"]}"#,
        )?;
        fs::write(dir_arch.join("tokenizer.json"), "{}")?;
        fs::write(dir_arch.join("model.safetensors"), b"stub")?;
        let spec = registry
            .detect_with_hint("custom-rr", "generic-dir", &dir_arch)
            .context("ForSequenceClassification must detect as cross-encoder-rerank")?;
        assert_eq!(spec.id(), Some("custom-rr"));
        assert_eq!(spec.family(), Some("cross-encoder-rerank"));
        spec.validate()?;

        let dir_name = tmp.path().join("bge-reranker-v2-m3");
        fs::create_dir_all(&dir_name)?;
        fs::write(
            dir_name.join("config.json"),
            r#"{"model_type":"xlm-roberta"}"#,
        )?;
        fs::write(dir_name.join("tokenizer.json"), "{}")?;
        fs::write(dir_name.join("model.safetensors"), b"stub")?;
        assert_eq!(
            detect_encoder_checkpoint_with_hint("rr", "BAAI--bge-reranker-v2-m3", &dir_name),
            Some(EncoderCheckpointKind::CrossEncoderRerank)
        );
        let spec = registry
            .detect_with_hint("rr", "BAAI--bge-reranker-v2-m3", &dir_name)
            .context("bge-reranker-v2-m3 hint must detect as cross-encoder-rerank")?;
        assert_eq!(spec.family(), Some("cross-encoder-rerank"));

        // Real SafeTensors checkpoint with NO architectures field and NO reranker name,
        // distinguished purely via header-only `classifier.out_proj.weight` inspection!
        let dir_hdr = tmp.path().join("opaque-ckpt");
        fs::create_dir_all(&dir_hdr)?;
        write_synthetic_xlmr_checkpoint(&dir_hdr, true)?;
        fs::write(
            dir_hdr.join("config.json"),
            r#"{"model_type":"xlm-roberta","vocab_size":64,"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":48}"#,
        )?;
        let spec = registry
            .detect("opaque-ckpt", &dir_hdr)
            .context("header classifier.out_proj.weight must detect as cross-encoder-rerank")?;
        assert_eq!(spec.family(), Some("cross-encoder-rerank"));
    }

    // 5. Zero regression on specialized families (`qwen3-embedding`, `qwen3-reranker`, `mla-lm`,
    //    `qwen4`, `z-image`).
    {
        let q3e = tmp.path().join("Qwen--Qwen3-Embedding-0.6B");
        fs::create_dir_all(&q3e)?;
        fs::write(q3e.join("config.json"), r#"{"model_type":"qwen3"}"#)?;
        fs::write(q3e.join("tokenizer.json"), "{}")?;
        fs::write(q3e.join("model.safetensors"), b"stub")?;
        let spec = registry
            .detect("Qwen--Qwen3-Embedding-0.6B", &q3e)
            .context("q3e")?;
        assert_eq!(spec.family(), Some("qwen3-embedding"));

        let q3r = tmp.path().join("Qwen--Qwen3-Reranker-0.6B");
        fs::create_dir_all(&q3r)?;
        fs::write(q3r.join("config.json"), r#"{"model_type":"qwen3"}"#)?;
        fs::write(q3r.join("tokenizer.json"), "{}")?;
        fs::write(q3r.join("model.safetensors"), b"stub")?;
        let spec = registry
            .detect("Qwen--Qwen3-Reranker-0.6B", &q3r)
            .context("q3r")?;
        assert_eq!(spec.family(), Some("qwen3-reranker"));

        #[cfg(feature = "mla")]
        {
            let mla = tmp.path().join("deepseek-v3");
            fs::create_dir_all(&mla)?;
            fs::write(mla.join("config.json"), r#"{"model_type":"deepseek_v3"}"#)?;
            fs::write(mla.join("tokenizer.json"), "{}")?;
            fs::write(mla.join("model.safetensors"), b"stub")?;
            let spec = registry.detect("ds-v3", &mla).context("mla")?;
            assert_eq!(spec.family(), Some("mla-lm"));
        }

        #[cfg(feature = "qwen4")]
        {
            let q4 = tmp.path().join("qwen4-check");
            fs::create_dir_all(&q4)?;
            fs::write(q4.join("config.json"), r#"{"model_type":"qwen4_moe"}"#)?;
            fs::write(q4.join("tokenizer.json"), "{}")?;
            fs::write(q4.join("model.safetensors"), b"stub")?;
            let spec = registry.detect("qwen4-check", &q4).context("q4")?;
            assert_eq!(spec.family(), Some("qwen4"));
        }
    }

    // 6. HfCache discovery finds blueprint-lm, bi-encoder, and cross-encoder-rerank snapshots.
    let hub = tmp.path().join("hub");
    for (repo, cfg) in [
        ("Qwen--Qwen3-30B-A3B", r#"{"model_type":"qwen3_moe"}"#),
        ("BAAI--bge-m3", r#"{"model_type":"xlm-roberta"}"#),
        (
            "BAAI--bge-reranker-v2-m3",
            r#"{"model_type":"xlm-roberta","architectures":["XLMRobertaForSequenceClassification"]}"#,
        ),
    ] {
        let snap = hub.join(format!("models--{repo}/snapshots/main"));
        fs::create_dir_all(&snap)?;
        fs::write(snap.join("config.json"), cfg)?;
        fs::write(snap.join("tokenizer.json"), "{}")?;
        fs::write(snap.join("model.safetensors"), b"stub")?;
    }
    let found = hf_cache(&hub).discover()?;
    assert!(
        found
            .iter()
            .any(|s| s.id() == Some("Qwen--Qwen3-30B-A3B") && s.family() == Some("blueprint-lm")),
        "missing blueprint-lm in {found:?}"
    );
    assert!(
        found
            .iter()
            .any(|s| s.id() == Some("BAAI--bge-m3") && s.family() == Some("bi-encoder")),
        "missing bi-encoder in {found:?}"
    );
    assert!(
        found.iter().any(|s| {
            s.id() == Some("BAAI--bge-reranker-v2-m3") && s.family() == Some("cross-encoder-rerank")
        }),
        "missing cross-encoder-rerank in {found:?}"
    );

    let mut collected = Vec::new();
    {
        let mut ctx = PluginRegisterCtx::for_specs(&mut collected);
        for spec in &found {
            registry.register(spec, &mut ctx)?;
        }
    }
    assert_eq!(collected.len(), 3);
    Ok(())
}

#[tokio::test]
async fn blueprint_lm_real_cpu_qwen3_moe_serves_chat_json_sse_and_400_checks() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let ckpt_dir = tmp.path().join("tiny-qwen3-moe");
    fs::create_dir_all(&ckpt_dir)?;
    write_synthetic_qwen3_moe_checkpoint(&ckpt_dir)?;

    let cpu = Arc::new(tensa::cpu::CpuContext::new());
    let engine = BlueprintLmEngine::load_cpu(cpu, &ckpt_dir, 128)
        .map_err(|e| anyhow::anyhow!("BlueprintLmEngine::load_cpu failed: {e}"))?;
    let metrics = Arc::new(BlueprintLmMetrics::new());
    let exec = Arc::new(DirectBlueprintLmExecutor::new(engine, Arc::clone(&metrics)));
    let app = BlueprintLmAppState::with_executor(
        "qwen3-moe-tiny".to_owned(),
        exec as Arc<dyn BlueprintLmExecutor>,
        metrics,
        DEFAULT_BLUEPRINT_MAX_BODY_BYTES,
        tensa_server::ShutdownSignal::new(),
    );

    let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
    let artifacts = ArtifactStore::open(tmp.path().join("artifacts"))?;
    let jobs = JobManager::new();
    let state = TensaServerState::new(models, jobs, artifacts, "test").with_blueprint_chat(app);
    let router = build_platform_router(state);

    // 1. Non-streaming POST /v1/chat/completions
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-moe-tiny",
                        "messages": [{"role": "user", "content": "hello rust gpu"}],
                        "max_tokens": 6,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "qwen3-moe-tiny");
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
    assert!(body["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);
    let reply = body["choices"][0]["message"]["content"]
        .as_str()
        .context("expected string reply")?;
    assert!(!reply.is_empty());

    // 2. Streaming SSE POST /v1/chat/completions hits prefix reuse + [DONE]
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-moe-tiny",
                        "messages": [{"role": "user", "content": "hello rust gpu"}],
                        "max_tokens": 6,
                        "temperature": 0.0,
                        "stream": true
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
    assert!(sse.contains("\"object\":\"chat.completion.chunk\""));
    assert!(sse.contains("data: [DONE]"));
    assert!(sse.contains("\"cached_tokens\":"));

    // 3. /v1/completions + /v1/messages/count_tokens + /metrics
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-moe-tiny",
                        "prompt": "hello tensa",
                        "max_tokens": 4,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-moe-tiny",
                        "messages": [{"role": "user", "content": "hello rust"}]
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let cnt: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert!(cnt["input_tokens"].as_u64().unwrap_or(0) > 0);

    let resp = router
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let prom = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
    assert!(
        prom.contains("blueprint_lm"),
        "metrics missing blueprint_lm"
    );

    // 4. 400 Bad Request checks
    for bad in [
        json!({ "model": "qwen3-moe-tiny", "messages": [] }),
        json!({ "model": "qwen3-moe-tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0 }),
        json!({ "model": "qwen3-moe-tiny", "messages": [{"role": "user", "content": "hi"}], "temperature": -0.5 }),
    ] {
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(bad.to_string()))?,
            )
            .await?;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "bad={bad}");
    }

    Ok(())
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[tokio::test]
async fn full_host_gpu_e2e_serves_blueprint_chat_bge_m3_embed_and_bge_reranker() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let moe_dir = tmp.path().join("qwen3-moe-tiny");
    let emb_dir = tmp.path().join("bge-m3-tiny");
    let rr_dir = tmp.path().join("bge-reranker-v2-m3-tiny");
    fs::create_dir_all(&moe_dir)?;
    fs::create_dir_all(&emb_dir)?;
    fs::create_dir_all(&rr_dir)?;

    write_synthetic_qwen3_moe_checkpoint(&moe_dir)?;
    write_synthetic_xlmr_checkpoint(&emb_dir, false)?;
    write_synthetic_xlmr_checkpoint(&rr_dir, true)?;

    let registry = builtin_registry();
    let moe_spec = registry
        .detect_with_hint("qwen3-moe-tiny", "Qwen--Qwen3-30B-A3B", &moe_dir)
        .context("detect blueprint-lm")?;
    assert_eq!(moe_spec.family(), Some("blueprint-lm"));

    let emb_spec = registry
        .detect_with_hint("bge-m3-tiny", "BAAI--bge-m3", &emb_dir)
        .context("detect bi-encoder")?;
    assert_eq!(emb_spec.family(), Some("bi-encoder"));

    let rr_spec = registry
        .detect_with_hint("bge-rerank-tiny", "BAAI--bge-reranker-v2-m3", &rr_dir)
        .context("detect cross-encoder-rerank")?;
    assert_eq!(rr_spec.family(), Some("cross-encoder-rerank"));

    let mut builder = TensaHost::builder()
        .data_dir(tmp.path().join("data"))
        .default_chat_model("qwen3-moe-tiny");
    builder = registry.register_into_builder(builder, &moe_spec)?;
    builder = registry.register_into_builder(builder, &emb_spec)?;
    builder = registry.register_into_builder(builder, &rr_spec)?;
    let host = match builder.build().await {
        Ok(host) => host,
        Err(err) if err.to_string().contains("no GPU device available") => {
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    };
    let router = host.router();

    // 1. GET /v1/models lists all three models under their respective families.
    let resp = router
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let models_json: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    let data = models_json["data"].as_array().context("data array")?;
    assert!(
        data.iter()
            .any(|m| m["id"] == "qwen3-moe-tiny" && m["owned_by"] == "blueprint-lm"),
        "missing blueprint-lm in /v1/models: {models_json}"
    );
    assert!(
        data.iter()
            .any(|m| m["id"] == "bge-m3-tiny" && m["owned_by"] == "bi-encoder"),
        "missing bi-encoder in /v1/models: {models_json}"
    );
    assert!(
        data.iter()
            .any(|m| m["id"] == "bge-rerank-tiny" && m["owned_by"] == "cross-encoder-rerank"),
        "missing cross-encoder-rerank in /v1/models: {models_json}"
    );

    // 2. POST /v1/chat/completions (JSON + SSE) on synthetic qwen3_moe blueprint checkpoint.
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-moe-tiny",
                        "messages": [{"role": "user", "content": "hello rust gpu"}],
                        "max_tokens": 5,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let chat_body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(chat_body["model"], "qwen3-moe-tiny");
    assert!(
        chat_body["usage"]["completion_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen3-moe-tiny",
                        "messages": [{"role": "user", "content": "hello rust gpu"}],
                        "max_tokens": 5,
                        "temperature": 0.0,
                        "stream": true
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
    assert!(sse.contains("\"object\":\"chat.completion.chunk\""));
    assert!(sse.contains("data: [DONE]"));

    // 3. POST /v1/embeddings on synthetic xlm-roberta (bge-m3) checkpoint.
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "bge-m3-tiny",
                        "input": ["hello rust gpu", "tensa search engine"]
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let emb_body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(emb_body["object"], "list");
    let emb_items = emb_body["data"].as_array().context("embeddings data")?;
    assert_eq!(emb_items.len(), 2);
    let vec0 = emb_items[0]["embedding"].as_array().context("vec0")?;
    assert_eq!(vec0.len(), 32);
    let l2: f64 = vec0
        .iter()
        .map(|v| {
            let x = v.as_f64().unwrap_or(0.0);
            x * x
        })
        .sum::<f64>()
        .sqrt();
    assert!((l2 - 1.0).abs() < 1e-3, "expected unit L2 norm, got {l2}");

    // 4. POST /v1/rerank on synthetic xlm-roberta (bge-reranker-v2-m3) checkpoint.
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/rerank")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "bge-rerank-tiny",
                        "query": "rust gpu search",
                        "documents": ["tensa rust gpu engine", "hello world"],
                        "return_documents": true
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let rr_body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    let results = rr_body["results"].as_array().context("rerank results")?;
    assert_eq!(results.len(), 2);
    let s0 = results[0]["relevance_score"].as_f64().context("score 0")?;
    let s1 = results[1]["relevance_score"].as_f64().context("score 1")?;
    assert!((0.0..=1.0).contains(&s0), "score0 out of [0,1]: {s0}");
    assert!((0.0..=1.0).contains(&s1), "score1 out of [0,1]: {s1}");
    assert!(s0 >= s1, "results must be sorted descending: {s0} < {s1}");
    assert!(results[0]["document"]["text"].as_str().is_some());

    host.shutdown().await?;
    Ok(())
}
