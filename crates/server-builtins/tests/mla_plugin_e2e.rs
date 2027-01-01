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

mod common;

use std::{fs, path::Path, sync::Arc};

use anyhow::{Context, Result};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use axum::http::StatusCode;
use common::{
    assert_chat_engine_http_surface,
    fixtures::{
        TensorBuilder, build_minimal_gguf, write_stub_hf_checkpoint, write_wordlevel_tokenizer,
    },
    new_test_server_state,
};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use common::{assert_host_chat_json_and_sse, get_json};
use serde_json::json;
use tensa_runtime::ModelCapability;
use tensa_server::host::{ModelDiscovery as _, TensaHost};
use tensa_server_builtins::{
    PluginRegisterCtx, TensaServerStateExt as _, build_platform_router, builtin_registry, hf_cache,
    is_mla_lm_checkpoint,
    mla_lm::{
        DEFAULT_MLA_MAX_BODY_BYTES, DirectMlaLmExecutor, MlaLmAppState, MlaLmEngine, MlaLmExecutor,
        MlaLmMetrics,
    },
};

const MLA_TOKENS: &[(&str, usize)] = &[
    ("<unk>", 0),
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
    write_wordlevel_tokenizer(dir, vocab, MLA_TOKENS, "<unk>")?;

    let mut st = TensorBuilder::new();
    st.put_bf16_det("model.embed_tokens.weight", vec![vocab, d], 10, 0.2);
    st.put_norm_bf16_det("model.norm.weight", d, 11);
    st.put_linear_bf16("lm_head", vocab, d, 12, 0.12, None);

    for l in 0..2_usize {
        let lp = format!("model.layers.{l}");
        let base = 100_u64 * (l as u64 + 1);
        st.put_norm_bf16_det(format!("{lp}.input_layernorm.weight"), d, base + 1);
        st.put_norm_bf16_det(format!("{lp}.post_attention_layernorm.weight"), d, base + 2);
        let ap = format!("{lp}.self_attn");
        match q_lora_rank {
            None => st.put_linear_bf16(
                &format!("{ap}.q_proj"),
                h * (dn + dr),
                d,
                base + 3,
                0.12,
                None,
            ),
            Some(qr) => {
                st.put_linear_bf16(&format!("{ap}.q_a_proj"), qr, d, base + 3, 0.12, None);
                st.put_norm_bf16_det(format!("{ap}.q_a_layernorm.weight"), qr, base + 4);
                st.put_linear_bf16(
                    &format!("{ap}.q_b_proj"),
                    h * (dn + dr),
                    qr,
                    base + 5,
                    0.12,
                    None,
                );
            }
        }
        st.put_linear_bf16(
            &format!("{ap}.kv_a_proj_with_mqa"),
            dk + dr,
            d,
            base + 6,
            0.12,
            None,
        );
        st.put_norm_bf16_det(format!("{ap}.kv_a_layernorm.weight"), dk, base + 7);
        st.put_linear_bf16(
            &format!("{ap}.kv_b_proj"),
            h * (dn + dv),
            dk,
            base + 8,
            0.12,
            None,
        );
        st.put_linear_bf16(&format!("{ap}.o_proj"), d, h * dv, base + 9, 0.12, None);

        let mp = format!("{lp}.mlp");
        if l == 0 {
            st.put_swiglu_bf16(&mp, d, inter, base + 10, 0.12);
        } else {
            st.put_linear_bf16(&format!("{mp}.gate"), n_exp, d, base + 20, 0.12, None);
            for e in 0..n_exp {
                st.put_swiglu_bf16(
                    &format!("{mp}.experts.{e}"),
                    d,
                    moe_inter,
                    base + 30 + (e as u64) * 5,
                    0.12,
                );
            }
            st.put_swiglu_bf16(
                &format!("{mp}.shared_experts"),
                d,
                moe_inter * n_shared,
                base + 80,
                0.12,
            );
        }
    }

    st.write_to(&dir.join("model.safetensors"))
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

    // 1. All three Hugging Face MLA-LM model_type variants + GGUF `deepseek2`.
    for (repo_id, model_type) in [
        ("deepseek-ai--DeepSeek-V2-Lite-Chat", "deepseek_v2"),
        ("deepseek-ai--DeepSeek-V3", "deepseek_v3"),
        ("moonshotai--Moonlight-16B-A3B-Instruct", "moonlight"),
    ] {
        let dir = tmp.path().join(repo_id);
        write_stub_hf_checkpoint(&dir, &format!(r#"{{"model_type":"{model_type}"}}"#))?;
        assert!(is_mla_lm_checkpoint(&dir));

        let spec = registry
            .detect(repo_id, &dir)
            .with_context(|| format!("expected detection for {model_type}"))?;
        assert_eq!(spec.id(), Some(repo_id));
        assert_eq!(spec.family(), Some("mla-lm"));
        spec.validate()?;

        let aliased = registry
            .detect_with_hint("custom-alias", repo_id, &dir)
            .context("expected aliased detection")?;
        assert_eq!(aliased.id(), Some("custom-alias"));
        assert_eq!(aliased.family(), Some("mla-lm"));
    }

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
    write_stub_hf_checkpoint(
        &hub_root.join("models--deepseek-ai--DeepSeek-V2-Lite-Chat/snapshots/main"),
        r#"{"model_type":"deepseek_v2"}"#,
    )?;
    let discovered = hf_cache(&hub_root).discover()?;
    assert!(
        discovered
            .iter()
            .any(|s| s.id() == Some("deepseek-ai--DeepSeek-V2-Lite-Chat")
                && s.family() == Some("mla-lm")),
        "HfCache must discover MLA-LM checkpoint, got {discovered:?}"
    );

    // 4. Priority ordering: specialized families always appear before generic `causal-lm`.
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
        write_stub_hf_checkpoint(&q4_dir, r#"{"model_type":"qwen4_moe"}"#)?;
        let spec = registry
            .detect("qwen4-test", &q4_dir)
            .context("expected qwen4 detection")?;
        assert_eq!(spec.family(), Some("qwen4"));
    }
    Ok(())
}

#[tokio::test]
async fn mla_lm_real_cpu_engine_serves_chat_json_sse_models_and_400_checks() -> Result<()> {
    let (tmp, state) = new_test_server_state("test")?;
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
    let router = build_platform_router(state.with_mla_chat(app));

    assert_chat_engine_http_surface(
        &router,
        "deepseek-v2-tiny",
        "hello world",
        "hello deepseek mla",
        "hello world",
        "mla_lm",
        &[
            json!({ "model": "deepseek-v2-tiny", "messages": [] }),
            json!({ "model": "deepseek-v2-tiny", "messages": [{"role": "bogus", "content": "hi"}] }),
            json!({ "model": "deepseek-v2-tiny", "messages": [{"role": "user", "content": "hi"}], "temperature": -1.0 }),
            json!({ "model": "deepseek-v2-tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0 }),
        ],
    )
    .await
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
    let (st, models_json) = get_json(&router, "/v1/models").await?;
    assert_eq!(st, StatusCode::OK);
    assert!(
        models_json["data"]
            .as_array()
            .context("data array")?
            .iter()
            .any(|m| m["id"] == "ds-v3-tiny" && m["owned_by"] == "mla-lm"),
        "expected ds-v3-tiny in /v1/models: {models_json}"
    );

    // 2. Real Metal GPU on-demand load + absorbed-MLA chat completion (JSON + SSE).
    assert_host_chat_json_and_sse(&router, "ds-v3-tiny", "hello deepseek").await?;

    host.shutdown().await?;
    Ok(())
}
