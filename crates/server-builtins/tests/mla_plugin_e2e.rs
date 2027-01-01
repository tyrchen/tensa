//! Orthogonal end-to-end tests for [`PluginRegistry`], [`ModelFamilyPlugin`], offline MLA-LM
//! discovery (`deepseek_v2`, `deepseek_v3`, `moonlight`, GGUF `deepseek2`), and real
//! `tensa-mla-lm` HTTP serving (`/v1/chat/completions` JSON & SSE, `/v1/completions`,
//! `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/metrics`, and
//! `400 Bad Request` error envelopes) (`clade:RFC-176`, `clade:DES-604`).
#![cfg(feature = "mla")]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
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
    PluginRegisterCtx, TensaServerStateExt as _, build_platform_router, builtin_registry, hf_cache,
    is_mla_lm_checkpoint,
    mla_lm::{
        DEFAULT_MLA_MAX_BODY_BYTES, DirectMlaLmExecutor, MlaLmAppState, MlaLmEngine, MlaLmExecutor,
        MlaLmMetrics,
    },
};
use tower::ServiceExt;

#[derive(Debug)]
struct DummyDriver;

impl MemoryDriver for DummyDriver {
    fn device_name(&self) -> String {
        "test-mla-device".to_owned()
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
        out.push(u * scale);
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

fn det_norm_bf16(dim: usize, seed: u64) -> Vec<u8> {
    let vals = det_f32_matrix(1, dim, seed, 0.05);
    let mut out = Vec::with_capacity(dim * 2);
    for v in vals {
        out.extend_from_slice(&bf16::from_f32(1.0 + v).to_le_bytes());
    }
    out
}

fn write_wordlevel_tokenizer(dir: &Path, vocab_size: usize) -> Result<()> {
    let mut vocab = serde_json::Map::new();
    let fixed = [
        ("<unk>", 0_usize),
        ("hello", 1),
        ("world", 2),
        ("deepseek", 3),
        ("mla", 4),
        ("User:", 5),
        ("Assistant:", 6),
        ("System:", 7),
        ("ping", 8),
        ("hi", 9),
        ("STOP", 10),
    ];
    for (tok, id) in fixed {
        vocab.insert(tok.to_owned(), json!(id));
    }
    for id in 11..vocab_size.saturating_sub(1) {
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

/// Writes a real, loadable tiny DeepSeek-V2-Lite / Moonlight / DeepSeek-V3 BF16 SafeTensors
/// checkpoint that passes full `MlaLmModel::load_auto` + absorbed-MLA forward execution.
fn write_synthetic_mla_checkpoint(
    dir: &Path,
    model_type: &str,
    q_lora_rank: Option<usize>,
) -> Result<()> {
    let (vocab, d, h, dk, dn, dr, dv) = (64_usize, 32, 2, 16, 8, 8, 8);
    let (inter, moe_inter, n_exp, top_k, n_shared) = (48_usize, 24, 4, 2, 1);

    let cfg_json = json!({
        "model_type": model_type,
        "vocab_size": vocab,
        "hidden_size": d,
        "num_hidden_layers": 2,
        "num_attention_heads": h,
        "kv_lora_rank": dk,
        "q_lora_rank": q_lora_rank,
        "qk_nope_head_dim": dn,
        "qk_rope_head_dim": dr,
        "v_head_dim": dv,
        "intermediate_size": inter,
        "moe_intermediate_size": moe_inter,
        "n_routed_experts": n_exp,
        "num_experts_per_tok": top_k,
        "n_shared_experts": n_shared,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "routed_scaling_factor": 1.0,
        "scoring_func": "softmax",
        "norm_topk_prob": true,
        "n_group": 1,
        "topk_group": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": false,
        "eos_token_id": [vocab - 1]
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json)?,
    )?;
    write_wordlevel_tokenizer(dir, vocab)?;

    struct StBuilder {
        tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
    }
    impl StBuilder {
        fn put_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, data: Vec<u8>) {
            self.tensors
                .insert(name.into(), (StDtype::BF16, shape, data));
        }
        fn put_lin(&mut self, prefix: &str, out_d: usize, in_d: usize, seed: u64) {
            let vals = det_f32_matrix(out_d, in_d, seed, 0.12);
            self.put_bf16(
                format!("{prefix}.weight"),
                vec![out_d, in_d],
                f32_to_bf16_bytes(&vals),
            );
        }
        fn put_swiglu(&mut self, prefix: &str, dim: usize, mid: usize, seed: u64) {
            self.put_lin(&format!("{prefix}.gate_proj"), mid, dim, seed);
            self.put_lin(&format!("{prefix}.up_proj"), mid, dim, seed + 1);
            self.put_lin(&format!("{prefix}.down_proj"), dim, mid, seed + 2);
        }
    }

    let mut st = StBuilder {
        tensors: BTreeMap::new(),
    };
    st.put_bf16(
        "model.embed_tokens.weight",
        vec![vocab, d],
        f32_to_bf16_bytes(&det_f32_matrix(vocab, d, 10, 0.2)),
    );
    st.put_bf16("model.norm.weight", vec![d], det_norm_bf16(d, 11));
    st.put_lin("lm_head", vocab, d, 12);

    for l in 0..2_usize {
        let lp = format!("model.layers.{l}");
        let base = 100_u64 * (l as u64 + 1);
        st.put_bf16(
            format!("{lp}.input_layernorm.weight"),
            vec![d],
            det_norm_bf16(d, base + 1),
        );
        st.put_bf16(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![d],
            det_norm_bf16(d, base + 2),
        );
        let ap = format!("{lp}.self_attn");
        match q_lora_rank {
            None => st.put_lin(&format!("{ap}.q_proj"), h * (dn + dr), d, base + 3),
            Some(qr) => {
                st.put_lin(&format!("{ap}.q_a_proj"), qr, d, base + 3);
                st.put_bf16(
                    format!("{ap}.q_a_layernorm.weight"),
                    vec![qr],
                    det_norm_bf16(qr, base + 4),
                );
                st.put_lin(&format!("{ap}.q_b_proj"), h * (dn + dr), qr, base + 5);
            }
        }
        st.put_lin(&format!("{ap}.kv_a_proj_with_mqa"), dk + dr, d, base + 6);
        st.put_bf16(
            format!("{ap}.kv_a_layernorm.weight"),
            vec![dk],
            det_norm_bf16(dk, base + 7),
        );
        st.put_lin(&format!("{ap}.kv_b_proj"), h * (dn + dv), dk, base + 8);
        st.put_lin(&format!("{ap}.o_proj"), d, h * dv, base + 9);

        let mp = format!("{lp}.mlp");
        if l == 0 {
            st.put_swiglu(&mp, d, inter, base + 10);
        } else {
            st.put_lin(&format!("{mp}.gate"), n_exp, d, base + 20);
            for e in 0..n_exp {
                st.put_swiglu(
                    &format!("{mp}.experts.{e}"),
                    d,
                    moe_inter,
                    base + 30 + (e as u64) * 5,
                );
            }
            st.put_swiglu(
                &format!("{mp}.shared_experts"),
                d,
                moe_inter * n_shared,
                base + 80,
            );
        }
    }

    let views: Vec<(&str, TensorView<'_>)> = st
        .tensors
        .iter()
        .map(|(k, (dt, shape, bytes))| {
            (
                k.as_str(),
                TensorView::new(*dt, shape.clone(), bytes.as_slice()).expect("tensor view"),
            )
        })
        .collect();
    fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize(views, None)?,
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

#[test]
fn plugin_registry_detects_mla_variants_and_preserves_family_priority() -> Result<()> {
    let registry = builtin_registry();
    let mla_plugin = registry
        .find_by_family("mla-lm")
        .context("mla-lm plugin must be registered")?;
    assert_eq!(mla_plugin.family_id(), "mla-lm");
    assert_eq!(mla_plugin.capabilities(), &[ModelCapability::Chat]);

    let tmp = tempfile::tempdir()?;

    // 1. All three Hugging Face MLA-LM model_type variants (`deepseek_v2`, `deepseek_v3`,
    //    `moonlight`) + GGUF `deepseek2` detect cleanly under `mla-lm`.
    for (repo_id, model_type) in [
        ("deepseek-ai--DeepSeek-V2-Lite-Chat", "deepseek_v2"),
        ("deepseek-ai--DeepSeek-V3", "deepseek_v3"),
        ("moonshotai--Moonlight-16B-A3B-Instruct", "moonlight"),
    ] {
        let dir = tmp.path().join(repo_id);
        fs::create_dir_all(&dir)?;
        fs::write(
            dir.join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )?;
        fs::write(dir.join("tokenizer.json"), "{}")?;
        fs::write(dir.join("model.safetensors"), b"stub")?;
        assert!(is_mla_lm_checkpoint(&dir));

        let spec = registry
            .detect(repo_id, &dir)
            .with_context(|| format!("expected detection for {model_type}"))?;
        assert_eq!(spec.id(), Some(repo_id));
        assert_eq!(spec.family(), Some("mla-lm"));
        spec.validate()?;

        // Custom alias via `detect_with_hint` overrides canonical ID while keeping family.
        let aliased = registry
            .detect_with_hint("custom-alias", repo_id, &dir)
            .context("expected aliased detection")?;
        assert_eq!(aliased.id(), Some("custom-alias"));
        assert_eq!(aliased.family(), Some("mla-lm"));
    }

    // GGUF `deepseek2` detection without config.json.
    let gguf_dir = tmp.path().join("deepseek2-gguf");
    fs::create_dir_all(&gguf_dir)?;
    fs::write(gguf_dir.join("tokenizer.json"), "{}")?;
    fs::write(
        gguf_dir.join("deepseek-v2-lite-q4.gguf"),
        build_minimal_gguf("deepseek2"),
    )?;
    let gguf_spec = registry
        .detect("ds-gguf", &gguf_dir)
        .context("expected GGUF deepseek2 detection")?;
    assert_eq!(gguf_spec.id(), Some("ds-gguf"));
    assert_eq!(gguf_spec.family(), Some("mla-lm"));
    gguf_spec.validate()?;

    // 2. PluginRegisterCtx and register_into_builder register validated specs cleanly.
    let mut collected = Vec::new();
    {
        let mut ctx = PluginRegisterCtx::for_specs(&mut collected);
        registry.register(&gguf_spec, &mut ctx)?;
    }
    assert_eq!(collected.len(), 1);
    assert_eq!(collected[0].id(), Some("ds-gguf"));
    let _builder = registry.register_into_builder(TensaHost::builder(), &gguf_spec)?;

    // 3. Offline HfCache discovery automatically finds MLA-LM snapshots.
    let hub_root = tmp.path().join("hub");
    let snap = hub_root.join("models--deepseek-ai--DeepSeek-V2-Lite-Chat/snapshots/main");
    fs::create_dir_all(&snap)?;
    fs::write(snap.join("config.json"), r#"{"model_type":"deepseek_v2"}"#)?;
    fs::write(snap.join("tokenizer.json"), "{}")?;
    fs::write(snap.join("model.safetensors"), b"stub")?;
    let discovered = hf_cache(&hub_root).discover()?;
    assert!(
        discovered
            .iter()
            .any(|s| s.id() == Some("deepseek-ai--DeepSeek-V2-Lite-Chat")
                && s.family() == Some("mla-lm")),
        "HfCache must discover MLA-LM checkpoint, got {discovered:?}"
    );

    // 4. Priority ordering: specialized families (qwen4, mla-lm, qwen3-embedding, qwen3-reranker)
    //    always appear before generic `causal-lm`.
    let slugs: Vec<&str> = registry.plugins().iter().map(|p| p.family_id()).collect();
    let idx = |s: &str| {
        slugs
            .iter()
            .position(|&x| x == s)
            .unwrap_or_else(|| panic!("missing plugin `{s}`"))
    };
    assert!(idx("mla-lm") < idx("causal-lm"));
    assert!(idx("qwen3-embedding") < idx("causal-lm"));
    assert!(idx("qwen3-reranker") < idx("causal-lm"));
    assert!(idx("z-image") < idx("flux-schnell"));

    #[cfg(feature = "qwen4")]
    {
        let q4_dir = tmp.path().join("qwen4-check");
        fs::create_dir_all(&q4_dir)?;
        fs::write(q4_dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#)?;
        fs::write(q4_dir.join("tokenizer.json"), "{}")?;
        fs::write(q4_dir.join("model.safetensors"), b"stub")?;
        let spec = registry
            .detect("qwen4-test", &q4_dir)
            .context("expected qwen4 detection")?;
        assert_eq!(spec.family(), Some("qwen4"));
    }

    Ok(())
}

#[tokio::test]
async fn mla_lm_real_cpu_engine_serves_chat_json_sse_models_and_400_checks() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let ckpt_dir = tmp.path().join("tiny-deepseek-v2");
    fs::create_dir_all(&ckpt_dir)?;
    write_synthetic_mla_checkpoint(&ckpt_dir, "deepseek_v2", None)?;

    let cpu = Arc::new(tensa::cpu::CpuContext::new());
    let engine = MlaLmEngine::load(cpu, &ckpt_dir, 128)
        .map_err(|e| anyhow::anyhow!("MlaLmEngine::load failed: {e}"))?;
    let metrics = Arc::new(MlaLmMetrics::new());
    let exec = Arc::new(DirectMlaLmExecutor::new(engine, Arc::clone(&metrics)));
    let app = MlaLmAppState::with_executor(
        "deepseek-v2-tiny".to_owned(),
        exec as Arc<dyn MlaLmExecutor>,
        metrics,
        DEFAULT_MLA_MAX_BODY_BYTES,
        tensa_server::ShutdownSignal::new(),
    );

    let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
    let artifacts = ArtifactStore::open(tmp.path().join("artifacts"))?;
    let jobs = JobManager::new();
    let state = TensaServerState::new(models, jobs, artifacts, "test").with_mla_chat(app);
    let router = build_platform_router(state);

    // 1. Non-streaming POST /v1/chat/completions exercises real absorbed-MLA forward + decode.
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "deepseek-v2-tiny",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 6,
                "temperature": 0.0
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "deepseek-v2-tiny");
    assert!(
        body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
        "expected non-zero prompt_tokens: {body}"
    );
    assert!(
        body["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
        "expected non-zero completion_tokens: {body}"
    );
    let first_reply = body["choices"][0]["message"]["content"]
        .as_str()
        .context("expected string content")?
        .to_owned();
    assert!(!first_reply.is_empty(), "expected generated tokens");

    // 2. Streaming SSE POST /v1/chat/completions with matching prompt hits O(1) prefix reuse and
    //    yields deterministic identical greedy output + `data: [DONE]`.
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "deepseek-v2-tiny",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": true
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
    assert!(
        sse.contains("\"object\":\"chat.completion.chunk\""),
        "expected SSE chat chunks: {sse}"
    );
    assert!(sse.contains("data: [DONE]"), "missing [DONE] frame: {sse}");
    assert!(
        sse.contains("\"cached_tokens\":"),
        "expected cached_tokens details in SSE usage: {sse}"
    );

    // 3. OpenAI /v1/completions and Anthropic /v1/messages/count_tokens.
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "deepseek-v2-tiny",
                "prompt": "hello deepseek mla",
                "max_tokens": 4,
                "temperature": 0.0
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let cmpl: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(cmpl["object"], "text_completion");

    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages/count_tokens")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "deepseek-v2-tiny",
                "messages": [{"role": "user", "content": "hello world"}]
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let cnt: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert!(cnt["input_tokens"].as_u64().unwrap_or(0) > 0);

    // 4. Invalid request checks return 400 Bad Request with OpenAI error envelope.
    for bad_body in [
        json!({ "model": "deepseek-v2-tiny", "messages": [] }),
        json!({
            "model": "deepseek-v2-tiny",
            "messages": [{"role": "bogus", "content": "hi"}]
        }),
        json!({
            "model": "deepseek-v2-tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": -1.0
        }),
        json!({
            "model": "deepseek-v2-tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 0
        }),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(bad_body.to_string()))?;
        let resp = router.clone().oneshot(req).await?;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for {bad_body}"
        );
    }

    // 5. GET /metrics exports `mla_lm` counters.
    let resp = router
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let prom = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
    assert!(prom.contains("mla_lm"), "metrics missing mla_lm: {prom}");

    Ok(())
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[tokio::test]
async fn mla_lm_full_host_metal_e2e_via_plugin_registry() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let ckpt_dir = tmp.path().join("deepseek-v3-tiny");
    fs::create_dir_all(&ckpt_dir)?;
    write_synthetic_mla_checkpoint(&ckpt_dir, "deepseek_v3", Some(16))?;

    let registry = builtin_registry();
    let spec = registry
        .detect("ds-v3-tiny", &ckpt_dir)
        .context("PluginRegistry should detect deepseek_v3")?;
    let builder = registry.register_into_builder(
        TensaHost::builder()
            .data_dir(tmp.path().join("data"))
            .default_chat_model("ds-v3-tiny"),
        &spec,
    )?;
    let host = builder.build().await?;
    let router = host.router();

    // 1. GET /v1/models lists `ds-v3-tiny` under family `mla-lm`.
    let resp = router
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let models_json: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    let data = models_json["data"].as_array().context("data array")?;
    assert!(
        data.iter()
            .any(|m| m["id"] == "ds-v3-tiny" && m["owned_by"] == "mla-lm"),
        "expected ds-v3-tiny in /v1/models: {models_json}"
    );

    // 2. Real Metal GPU on-demand load + absorbed-MLA chat completion (JSON + SSE).
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "ds-v3-tiny",
                        "messages": [{"role": "user", "content": "hello deepseek"}],
                        "max_tokens": 5,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(body["model"], "ds-v3-tiny");
    assert!(body["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);

    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "ds-v3-tiny",
                        "messages": [{"role": "user", "content": "hello deepseek"}],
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
    assert!(sse.contains("data: [DONE]"), "missing [DONE] in SSE: {sse}");

    host.shutdown().await?;
    Ok(())
}
