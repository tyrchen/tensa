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

mod common;

use std::{fs, path::Path, sync::Arc};

use anyhow::{Context, Result};
#[cfg(any(target_os = "macos", feature = "cuda"))]
use axum::http::StatusCode;
use common::{
    assert_chat_engine_http_surface,
    fixtures::{
        TensorBuilder, build_minimal_gguf, write_stub_hf_checkpoint, write_wordlevel_tokenizer,
    },
    new_test_server_state,
};
#[cfg(any(target_os = "macos", feature = "cuda"))]
use common::{assert_host_chat_json_and_sse, get_json, post_json_value};
use serde_json::json;
use tensa_runtime::ModelCapability;
use tensa_server::host::{ModelDiscovery as _, TensaHost};
use tensa_server_builtins::{
    EncoderCheckpointKind, PluginRegisterCtx, TensaServerStateExt as _,
    blueprint_lm::{
        BlueprintLmAppState, BlueprintLmEngine, BlueprintLmExecutor, BlueprintLmMetrics,
        DEFAULT_BLUEPRINT_MAX_BODY_BYTES, DirectBlueprintLmExecutor,
    },
    build_platform_router, builtin_registry, detect_encoder_checkpoint,
    detect_encoder_checkpoint_with_hint, hf_cache, is_blueprint_lm_checkpoint,
};

const BLUEPRINT_TOKENS: &[(&str, usize)] = &[
    ("<s>", 0),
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

/// Writes a real, loadable tiny `qwen3_moe` checkpoint compatible with `BlueprintDecoderModel`.
fn write_synthetic_qwen3_moe_checkpoint(dir: &Path) -> Result<()> {
    let (v, d, nh, nkv, hd, e_cnt, top_k, moe_i, sh_i) = (64, 64, 2, 1, 32, 4, 2, 48, 32);
    let (q_dim, kv_dim) = (nh * hd, nkv * hd);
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
    write_wordlevel_tokenizer(dir, v, BLUEPRINT_TOKENS, "<unk>")?;

    let mut st = TensorBuilder::new();
    st.put_bf16_det("model.embed_tokens.weight", vec![v, d], 1, 0.15);
    st.put_bf16_ones("model.layers.0.input_layernorm.weight", d);
    st.put_linear_bf16("model.layers.0.self_attn.q_proj", q_dim, d, 2, 0.1, None);
    st.put_linear_bf16("model.layers.0.self_attn.k_proj", kv_dim, d, 3, 0.1, None);
    st.put_linear_bf16("model.layers.0.self_attn.v_proj", kv_dim, d, 4, 0.1, None);
    st.put_linear_bf16("model.layers.0.self_attn.o_proj", d, q_dim, 5, 0.1, None);
    st.put_bf16_ones("model.layers.0.self_attn.q_norm.weight", hd);
    st.put_bf16_ones("model.layers.0.self_attn.k_norm.weight", hd);
    st.put_bf16_ones("model.layers.0.post_attention_layernorm.weight", d);
    st.put_linear_bf16("model.layers.0.mlp.gate", e_cnt, d, 6, 0.2, None);
    for ex in 0..e_cnt {
        st.put_swiglu_bf16(
            &format!("model.layers.0.mlp.experts.{ex}"),
            d,
            moe_i,
            20 + ex as u64 * 3,
            0.1,
        );
    }
    st.put_swiglu_bf16("model.layers.0.mlp.shared_expert", d, sh_i, 50, 0.1);
    st.put_bf16_ones("model.norm.weight", d);
    st.put_linear_bf16("lm_head", v, d, 60, 0.15, None);
    st.write_to(&dir.join("model.safetensors"))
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
    write_wordlevel_tokenizer(dir, v, BLUEPRINT_TOKENS, "<unk>")?;

    let mut st = TensorBuilder::new();
    st.put_bf16_det("embeddings.word_embeddings.weight", vec![v, h], 100, 0.2);
    st.put_bf16_det(
        "embeddings.position_embeddings.weight",
        vec![max_pos, h],
        101,
        0.1,
    );
    st.put_bf16_det(
        "embeddings.token_type_embeddings.weight",
        vec![1, h],
        102,
        0.05,
    );
    for ln in [
        "embeddings.LayerNorm",
        "encoder.layer.0.attention.output.LayerNorm",
        "encoder.layer.0.output.LayerNorm",
    ] {
        st.put_bf16_ones(format!("{ln}.weight"), h);
        st.put_bf16_zeros(format!("{ln}.bias"), h);
    }
    for (idx, pfx) in [
        "encoder.layer.0.attention.self.query",
        "encoder.layer.0.attention.self.key",
        "encoder.layer.0.attention.self.value",
        "encoder.layer.0.attention.output.dense",
    ]
    .iter()
    .enumerate()
    {
        st.put_linear_bf16(pfx, h, h, 103 + idx as u64 * 2, 0.15, Some(0.02));
    }
    st.put_linear_bf16(
        "encoder.layer.0.intermediate.dense",
        inter,
        h,
        111,
        0.15,
        Some(0.02),
    );
    st.put_linear_bf16(
        "encoder.layer.0.output.dense",
        h,
        inter,
        113,
        0.15,
        Some(0.02),
    );
    if with_classifier {
        st.put_linear_bf16("classifier.dense", h, h, 120, 0.15, Some(0.03));
        st.put_linear_bf16("classifier.out_proj", 1, h, 122, 0.25, None);
        st.put_bf16("classifier.out_proj.bias", vec![1], &[0.1]);
    }
    st.write_to(&dir.join("model.safetensors"))
}

#[test]
fn plugin_registry_detects_blueprint_bi_encoder_cross_encoder_and_preserves_priorities()
-> Result<()> {
    let registry = builtin_registry();
    assert_eq!(
        registry
            .find_by_family("blueprint-lm")
            .context("blueprint-lm plugin must be registered")?
            .capabilities(),
        &[ModelCapability::Chat]
    );
    for fam in ["bi-encoder", "cross-encoder-rerank"] {
        assert_eq!(
            registry
                .find_by_family(fam)
                .with_context(|| format!("{fam} plugin must be registered"))?
                .capabilities(),
            &[ModelCapability::Embed]
        );
    }

    // Verify priority ordering across all families.
    let slugs: Vec<&str> = registry.plugins().iter().map(|p| p.family_id()).collect();
    let idx = |s: &str| {
        slugs
            .iter()
            .position(|&x| x == s)
            .unwrap_or_else(|| panic!("missing plugin `{s}`"))
    };
    for (before, after) in [
        ("gemma4", "blueprint-lm"),
        ("qwen4", "blueprint-lm"),
        ("nemotron", "blueprint-lm"),
        ("mla-lm", "blueprint-lm"),
        ("qwen3-embedding", "blueprint-lm"),
        ("qwen3-reranker", "blueprint-lm"),
        ("cross-encoder-rerank", "bi-encoder"),
        ("bi-encoder", "blueprint-lm"),
        ("blueprint-lm", "causal-lm"),
        ("z-image", "flux-schnell"),
    ] {
        assert!(idx(before) < idx(after), "{before} must precede {after}");
    }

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
        write_stub_hf_checkpoint(&dir, &format!(r#"{{"model_type":"{model_type}"}}"#))?;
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
        write_stub_hf_checkpoint(&dir, &format!(r#"{{"model_type":"{model_type}"}}"#))?;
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
        write_stub_hf_checkpoint(
            &dir_arch,
            r#"{"model_type":"xlm-roberta","architectures":["XLMRobertaForSequenceClassification"]}"#,
        )?;
        let spec = registry
            .detect_with_hint("custom-rr", "generic-dir", &dir_arch)
            .context("ForSequenceClassification must detect as cross-encoder-rerank")?;
        assert_eq!(spec.id(), Some("custom-rr"));
        assert_eq!(spec.family(), Some("cross-encoder-rerank"));
        spec.validate()?;

        let dir_name = tmp.path().join("bge-reranker-v2-m3");
        write_stub_hf_checkpoint(&dir_name, r#"{"model_type":"xlm-roberta"}"#)?;
        assert_eq!(
            detect_encoder_checkpoint_with_hint("rr", "BAAI--bge-reranker-v2-m3", &dir_name),
            Some(EncoderCheckpointKind::CrossEncoderRerank)
        );
        let spec = registry
            .detect_with_hint("rr", "BAAI--bge-reranker-v2-m3", &dir_name)
            .context("bge-reranker-v2-m3 hint must detect as cross-encoder-rerank")?;
        assert_eq!(spec.family(), Some("cross-encoder-rerank"));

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
    for (dir_name, id, cfg, expected_family) in [
        (
            "Qwen--Qwen3-Embedding-0.6B",
            "Qwen--Qwen3-Embedding-0.6B",
            r#"{"model_type":"qwen3"}"#,
            "qwen3-embedding",
        ),
        (
            "Qwen--Qwen3-Reranker-0.6B",
            "Qwen--Qwen3-Reranker-0.6B",
            r#"{"model_type":"qwen3"}"#,
            "qwen3-reranker",
        ),
        #[cfg(feature = "mla")]
        (
            "deepseek-v3",
            "ds-v3",
            r#"{"model_type":"deepseek_v3"}"#,
            "mla-lm",
        ),
        #[cfg(feature = "qwen4")]
        (
            "qwen4-check",
            "qwen4-check",
            r#"{"model_type":"qwen4_moe"}"#,
            "qwen4",
        ),
    ] {
        let dir = tmp.path().join(dir_name);
        write_stub_hf_checkpoint(&dir, cfg)?;
        let spec = registry
            .detect(id, &dir)
            .with_context(|| format!("expected {expected_family}"))?;
        assert_eq!(spec.family(), Some(expected_family));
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
        write_stub_hf_checkpoint(&hub.join(format!("models--{repo}/snapshots/main")), cfg)?;
    }
    let found = hf_cache(&hub).discover()?;
    for (id, fam) in [
        ("Qwen--Qwen3-30B-A3B", "blueprint-lm"),
        ("BAAI--bge-m3", "bi-encoder"),
        ("BAAI--bge-reranker-v2-m3", "cross-encoder-rerank"),
    ] {
        assert!(
            found
                .iter()
                .any(|s| s.id() == Some(id) && s.family() == Some(fam)),
            "missing {fam} in {found:?}"
        );
    }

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
    let (tmp, state) = new_test_server_state("test")?;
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
    let router = build_platform_router(state.with_blueprint_chat(app));

    assert_chat_engine_http_surface(
        &router,
        "qwen3-moe-tiny",
        "hello rust gpu",
        "hello tensa",
        "hello rust",
        "blueprint_lm",
        &[
            json!({ "model": "qwen3-moe-tiny", "messages": [] }),
            json!({ "model": "qwen3-moe-tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0 }),
            json!({ "model": "qwen3-moe-tiny", "messages": [{"role": "user", "content": "hi"}], "temperature": -0.5 }),
        ],
    )
    .await
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[tokio::test]
async fn full_host_gpu_e2e_serves_blueprint_chat_bge_m3_embed_and_bge_reranker() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let (moe_dir, emb_dir, rr_dir) = (
        tmp.path().join("qwen3-moe-tiny"),
        tmp.path().join("bge-m3-tiny"),
        tmp.path().join("bge-reranker-v2-m3-tiny"),
    );
    for d in [&moe_dir, &emb_dir, &rr_dir] {
        fs::create_dir_all(d)?;
    }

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
    for spec in [&moe_spec, &emb_spec, &rr_spec] {
        builder = registry.register_into_builder(builder, spec)?;
    }
    let host = match builder.build().await {
        Ok(host) => host,
        Err(err) if err.to_string().contains("no GPU device available") => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let router = host.router();

    // 1. GET /v1/models lists all three models under their respective families.
    let (st, models_json) = get_json(&router, "/v1/models").await?;
    assert_eq!(st, StatusCode::OK);
    let data = models_json["data"].as_array().context("data array")?;
    for (id, fam) in [
        ("qwen3-moe-tiny", "blueprint-lm"),
        ("bge-m3-tiny", "bi-encoder"),
        ("bge-rerank-tiny", "cross-encoder-rerank"),
    ] {
        assert!(
            data.iter().any(|m| m["id"] == id && m["owned_by"] == fam),
            "missing {fam} in /v1/models: {models_json}"
        );
    }

    // 2. POST /v1/chat/completions (JSON + SSE) on synthetic qwen3_moe blueprint checkpoint.
    assert_host_chat_json_and_sse(&router, "qwen3-moe-tiny", "hello rust gpu").await?;

    // 3. POST /v1/embeddings on synthetic xlm-roberta (bge-m3) checkpoint.
    let (st, emb_body) = post_json_value(
        &router,
        "/v1/embeddings",
        json!({
            "model": "bge-m3-tiny",
            "input": ["hello rust gpu", "tensa search engine"]
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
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
    let (st, rr_body) = post_json_value(
        &router,
        "/v1/rerank",
        json!({
            "model": "bge-rerank-tiny",
            "query": "rust gpu search",
            "documents": ["tensa rust gpu engine", "hello world"],
            "return_documents": true
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    let results = rr_body["results"].as_array().context("rerank results")?;
    assert_eq!(results.len(), 2);
    for r in results {
        let score = r["relevance_score"].as_f64().context("relevance_score")?;
        assert!((0.0..=1.0).contains(&score), "score out of [0,1]: {score}");
        assert!(r["document"]["text"].as_str().is_some());
    }
    assert!(
        results[0]["relevance_score"].as_f64().unwrap()
            >= results[1]["relevance_score"].as_f64().unwrap()
    );

    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn blueprint_lm_continuous_batch_b8_sse_prefix_cache_cancel_and_parity() -> Result<()> {
    use std::sync::atomic::AtomicBool;

    use tensa_model_kit::{BlueprintBatchConfig, SamplerConfig};
    use tensa_server_builtins::blueprint_lm::{
        BlueprintLmChatInput, BlueprintLmDelta, BlueprintLmGenerationOptions, BlueprintLmMessage,
        BlueprintLmRole, BlueprintLmStreamEvent,
    };

    let tmp = tempfile::tempdir()?;
    let ckpt = tmp.path().join("qwen3_moe_batch");
    fs::create_dir_all(&ckpt)?;
    write_synthetic_qwen3_moe_checkpoint(&ckpt)?;

    let cpu = Arc::new(tensa::cpu::CpuContext::new());
    let mut ref_eng = BlueprintLmEngine::load_cpu(Arc::clone(&cpu), &ckpt, 128)
        .map_err(|e| anyhow::anyhow!(e))?;

    let shared_sys = "System: tensa rust gpu search engine";
    let prompts: Vec<(Vec<BlueprintLmMessage>, usize)> = (0..8_usize)
        .map(|i| {
            let user_text = match i % 4 {
                0 => "hello world rust",
                1 => "tensa gpu search",
                2 => "query document engine",
                _ => "hello tensa rust gpu",
            };
            (
                vec![
                    BlueprintLmMessage::text(BlueprintLmRole::System, shared_sys),
                    BlueprintLmMessage::text(BlueprintLmRole::User, format!("{user_text} {i}")),
                ],
                3 + (i % 4),
            )
        })
        .collect();

    // Exact B=1 greedy reference per prompt.
    let mut expected = Vec::with_capacity(prompts.len());
    let no_cancel = AtomicBool::new(false);
    for (msgs, max_tok) in &prompts {
        let toks = ref_eng.prompt_encoder().encode_chat(msgs, false)?;
        let opts = BlueprintLmGenerationOptions {
            max_tokens: *max_tok,
            sampler: SamplerConfig::default(),
            stop_sequences: Vec::new(),
            enable_thinking: false,
        };
        let res = ref_eng.generate_tokens(&toks, &opts, &no_cancel, |_| {})?;
        expected.push(res.text);
    }

    // B=8 concurrent streaming SSE through DirectBlueprintLmExecutor.
    let batch_eng = BlueprintLmEngine::load_cpu(Arc::clone(&cpu), &ckpt, 128)
        .map_err(|e| anyhow::anyhow!(e))?;
    let metrics = Arc::new(BlueprintLmMetrics::new());
    let exec = Arc::new(
        DirectBlueprintLmExecutor::try_new_with_batch_config(
            batch_eng,
            Arc::clone(&metrics),
            BlueprintBatchConfig::default()
                .with_max_num_seqs(8)
                .with_max_seq_len(128)
                .with_prefix_cache_capacity(16),
        )
        .map_err(|e| anyhow::anyhow!(e))?,
    );

    let mut handles = Vec::with_capacity(prompts.len());
    for (i, (msgs, max_tok)) in prompts.iter().cloned().enumerate() {
        let ex = Arc::clone(&exec);
        handles.push(tokio::spawn(async move {
            let mut rx = ex
                .generate_chat_stream(
                    BlueprintLmChatInput {
                        messages: msgs,
                        options: BlueprintLmGenerationOptions {
                            max_tokens: max_tok,
                            sampler: SamplerConfig::default(),
                            stop_sequences: Vec::new(),
                            enable_thinking: false,
                        },
                        keep_alive: None,
                    },
                    Arc::new(AtomicBool::new(false)),
                )
                .await?;
            let mut acc = String::new();
            let mut done = None;
            while let Some(ev) = rx.recv().await {
                match ev {
                    BlueprintLmStreamEvent::Delta(BlueprintLmDelta::Text(t)) => acc.push_str(&t),
                    BlueprintLmStreamEvent::Done(r) => done = Some(r),
                    BlueprintLmStreamEvent::Error(e) => {
                        return Err(anyhow::anyhow!("stream {i} error: {e}"));
                    }
                }
            }
            let r = done.context("missing Done event")?;
            assert_eq!(acc, r.text, "streamed delta concat mismatch on req {i}");
            Ok::<_, anyhow::Error>((i, r))
        }));
    }

    let mut any_cached = false;
    for h in handles {
        let (i, r) = h.await??;
        assert_eq!(
            r.text, expected[i],
            "B=8 greedy SSE parity mismatch on req {i}"
        );
        if r.cached_prompt_tokens > 0 {
            any_cached = true;
        }
    }
    assert!(
        any_cached,
        "expected prefix cache hits across shared-system B=8 requests"
    );

    // Early client disconnect cancellation: drop SSE receiver after first delta and verify
    // zero-leak KV slot reclamation (`active_slots() == 0`).
    let mut rx_drop = exec
        .generate_chat_stream(
            BlueprintLmChatInput {
                messages: prompts[0].0.clone(),
                options: BlueprintLmGenerationOptions {
                    max_tokens: 32,
                    sampler: SamplerConfig::default(),
                    stop_sequences: Vec::new(),
                    enable_thinking: false,
                },
                keep_alive: None,
            },
            Arc::new(AtomicBool::new(false)),
        )
        .await?;
    let _ = rx_drop.recv().await;
    drop(rx_drop);

    // Wait briefly for the actor thread to observe disconnect and reclaim the slot.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
    while exec.active_slots() != 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(
        exec.active_slots(),
        0,
        "KV slots leaked after early client disconnect: {:?}",
        exec.batch_stats()
    );
    assert!(
        exec.batch_stats().prefix_cache_hits > 0,
        "expected prefix_cache_hits > 0: {:?}",
        exec.batch_stats()
    );
    Ok(())
}
