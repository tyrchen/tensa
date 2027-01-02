//! Orthogonal end-to-end tests for [`BlueprintVlmPlugin`], multimodal VLM serving (`Qwen2.5-VL`,
//! `Pixtral`, `SigLIP2` + `DecoderBlueprint`), security/SSRF/dimension bounds, and `--kv-cache`
//! (`bf16`, `fp8`, `int8`, `rotq4`) runtime quantization & metadata exposure.
#![cfg(all(feature = "blueprint", feature = "image"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::unwrap_used
)]

mod common;

use std::{fs, io::Cursor, path::Path, sync::Arc};

use anyhow::{Context, Result};
use axum::http::StatusCode;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use common::{
    fixtures::{TensorBuilder, write_stub_hf_checkpoint, write_wordlevel_tokenizer},
    http::{get_json_parsed_val, post_json_parsed_val, post_json_text},
    new_test_server_state,
};
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::{Value, json};
use tensa_model_kit::KvQuantMode;
use tensa_runtime::ModelCapability;
use tensa_server::host::TensaHost;
use tensa_server_builtins::{
    KvCacheMode, TensaServerStateExt as _,
    blueprint_lm::{
        BlueprintVlmAppState, BlueprintVlmEngine, BlueprintVlmExecutor, BlueprintVlmMetrics,
        DEFAULT_BLUEPRINT_VLM_MAX_BODY_BYTES, DirectBlueprintVlmExecutor,
    },
    build_platform_router, builtin_registry, builtin_registry_with_kv_mode,
    is_blueprint_lm_checkpoint, is_blueprint_vlm_checkpoint,
};

const VLM_TOKENS: &[(&str, usize)] = &[
    ("<s>", 0),
    ("<pad>", 1),
    ("</s>", 2),
    ("<unk>", 3),
    ("hello", 4),
    ("describe", 5),
    ("image", 6),
    ("two", 7),
    ("images", 8),
    ("world", 9),
    ("<|image_pad|>", 10),
    ("User:", 11),
    ("Assistant:", 12),
    ("<|vision_start|>", 13),
    ("<|vision_end|>", 14),
    ("<|im_start|>", 15),
    ("<|im_end|>", 16),
];

fn make_png_data_uri(width: u32, height: u32, r: u8, g: u8, b: u8) -> Result<String> {
    let mut img = RgbImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgb([
            r.wrapping_add((x & 0x3F) as u8),
            g.wrapping_add((y & 0x3F) as u8),
            b,
        ]);
    }
    let mut bytes = Cursor::new(Vec::new());
    img.write_to(&mut bytes, ImageFormat::Png)?;
    Ok(format!(
        "data:image/png;base64,{}",
        BASE64.encode(bytes.into_inner())
    ))
}

fn add_decoder_tensors(
    st: &mut TensorBuilder,
    pfx: &str,
    v: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    inter: usize,
    qkv_bias: bool,
    seed: u64,
) {
    let (qd, kvd) = (nh * hd, nkv * hd);
    let b = qkv_bias.then_some(0.02);
    st.put_bf16_det(format!("{pfx}embed_tokens.weight"), vec![v, d], seed, 0.15);
    st.put_bf16_ones(format!("{pfx}layers.0.input_layernorm.weight"), d);
    st.put_linear_bf16(
        &format!("{pfx}layers.0.self_attn.q_proj"),
        qd,
        d,
        seed + 1,
        0.1,
        b,
    );
    st.put_linear_bf16(
        &format!("{pfx}layers.0.self_attn.k_proj"),
        kvd,
        d,
        seed + 2,
        0.1,
        b,
    );
    st.put_linear_bf16(
        &format!("{pfx}layers.0.self_attn.v_proj"),
        kvd,
        d,
        seed + 3,
        0.1,
        b,
    );
    st.put_linear_bf16(
        &format!("{pfx}layers.0.self_attn.o_proj"),
        d,
        qd,
        seed + 4,
        0.1,
        None,
    );
    st.put_bf16_ones(format!("{pfx}layers.0.post_attention_layernorm.weight"), d);
    st.put_swiglu_bf16(&format!("{pfx}layers.0.mlp"), d, inter, seed + 5, 0.1);
    st.put_bf16_ones(format!("{pfx}norm.weight"), d);
    st.put_linear_bf16("lm_head", v, d, seed + 10, 0.15, None);
}

fn write_synthetic_qwen2_5_vl_checkpoint(dir: &Path) -> Result<()> {
    let (vh, vi, v_heads, patch, tp, merge) = (64, 96, 4, 8, 2, 2);
    let (v, d, nh, nkv, hd, inter) = (64, 64, 2, 2, 32, 96);
    let cfg = json!({
        "model_type": "qwen2_5_vl",
        "vocab_size": v,
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "rope_scaling": { "mrope_section": [4, 6, 6] },
        "max_position_embeddings": 256,
        "tie_word_embeddings": false,
        "image_token_id": 10,
        "eos_token_id": [v - 1],
        "vision_config": {
            "model_type": "qwen2_5_vl",
            "hidden_size": vh,
            "intermediate_size": vi,
            "depth": 1,
            "num_heads": v_heads,
            "patch_size": patch,
            "temporal_patch_size": tp,
            "spatial_merge_size": merge,
            "in_chans": 3,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "out_hidden_size": d,
            "min_pixels": 256,
            "max_pixels": 4096
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    write_wordlevel_tokenizer(dir, v, VLM_TOKENS, "<unk>")?;

    let mut st = TensorBuilder::new();
    st.put_bf16_det(
        "visual.patch_embed.proj.weight",
        vec![vh, 3, tp, patch, patch],
        10,
        0.12,
    );
    st.put_bf16_ones("visual.blocks.0.norm1.weight", vh);
    st.put_linear_bf16("visual.blocks.0.attn.qkv", 3 * vh, vh, 11, 0.1, Some(0.02));
    st.put_linear_bf16("visual.blocks.0.attn.proj", vh, vh, 12, 0.1, Some(0.02));
    st.put_bf16_ones("visual.blocks.0.norm2.weight", vh);
    st.put_swiglu_bf16("visual.blocks.0.mlp", vh, vi, 13, 0.1);
    let merged_in = vh * merge * merge;
    st.put_bf16_ones("visual.merger.ln_q.weight", vh);
    st.put_linear_bf16(
        "visual.merger.mlp.0",
        merged_in,
        merged_in,
        20,
        0.08,
        Some(0.02),
    );
    st.put_linear_bf16("visual.merger.mlp.2", d, merged_in, 21, 0.08, Some(0.02));
    add_decoder_tensors(&mut st, "model.", v, d, nh, nkv, hd, inter, true, 30);
    st.write_to(&dir.join("model.safetensors"))
}

fn write_synthetic_pixtral_checkpoint(dir: &Path) -> Result<()> {
    let (vh, vi, v_heads, patch) = (64, 96, 4, 8);
    let (v, d, nh, nkv, hd, inter) = (64, 64, 2, 2, 32, 96);
    let cfg = json!({
        "model_type": "mistral3",
        "image_token_index": 10,
        "vision_config": {
            "model_type": "pixtral",
            "hidden_size": vh,
            "intermediate_size": vi,
            "num_hidden_layers": 1,
            "num_attention_heads": v_heads,
            "patch_size": patch,
            "image_size": 32,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10_000.0
        },
        "text_config": {
            "model_type": "mistral",
            "vocab_size": v,
            "hidden_size": d,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1_000_000.0,
            "max_position_embeddings": 256,
            "tie_word_embeddings": false,
            "eos_token_id": [v - 1]
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    write_wordlevel_tokenizer(dir, v, VLM_TOKENS, "<unk>")?;

    let mut st = TensorBuilder::new();
    st.put_bf16_det(
        "vision_tower.patch_conv.weight",
        vec![vh, 3, patch, patch],
        110,
        0.12,
    );
    st.put_bf16_ones(
        "vision_tower.transformer.layers.0.attention_norm.weight",
        vh,
    );
    st.put_linear_bf16(
        "vision_tower.transformer.layers.0.attention.q_proj",
        vh,
        vh,
        111,
        0.1,
        None,
    );
    st.put_linear_bf16(
        "vision_tower.transformer.layers.0.attention.k_proj",
        vh,
        vh,
        112,
        0.1,
        None,
    );
    st.put_linear_bf16(
        "vision_tower.transformer.layers.0.attention.v_proj",
        vh,
        vh,
        113,
        0.1,
        None,
    );
    st.put_linear_bf16(
        "vision_tower.transformer.layers.0.attention.o_proj",
        vh,
        vh,
        114,
        0.1,
        None,
    );
    st.put_bf16_ones("vision_tower.transformer.layers.0.ffn_norm.weight", vh);
    st.put_swiglu_bf16(
        "vision_tower.transformer.layers.0.feed_forward",
        vh,
        vi,
        115,
        0.1,
    );
    st.put_linear_bf16("multi_modal_projector.linear_1", d, vh, 120, 0.1, None);
    st.put_linear_bf16("multi_modal_projector.linear_2", d, d, 121, 0.1, None);
    add_decoder_tensors(
        &mut st,
        "language_model.model.",
        v,
        d,
        nh,
        nkv,
        hd,
        inter,
        false,
        130,
    );
    st.write_to(&dir.join("model.safetensors"))
}

#[test]
fn plugin_registry_detects_blueprint_vlm_families_with_strict_precedence() -> Result<()> {
    let registry = builtin_registry();
    assert_eq!(
        registry
            .find_by_family("blueprint-vlm")
            .context("blueprint-vlm plugin must be registered")?
            .capabilities(),
        &[ModelCapability::Chat]
    );

    let slugs: Vec<&str> = registry.plugins().iter().map(|p| p.family_id()).collect();
    let idx = |s: &str| {
        slugs
            .iter()
            .position(|&x| x == s)
            .unwrap_or_else(|| panic!("missing plugin `{s}`"))
    };
    for (before, after) in [
        ("gemma4", "blueprint-vlm"),
        ("qwen4", "blueprint-vlm"),
        ("unlimited-svg", "blueprint-vlm"),
        ("mla-lm", "blueprint-vlm"),
        ("blueprint-vlm", "blueprint-lm"),
        ("blueprint-lm", "causal-lm"),
    ] {
        assert!(idx(before) < idx(after), "{before} must precede {after}");
    }

    let tmp = tempfile::tempdir()?;
    for (repo_id, cfg) in [
        (
            "Qwen--Qwen2.5-VL-7B-Instruct",
            r#"{"model_type":"qwen2_5_vl","vision_config":{"model_type":"qwen2_5_vl"}}"#,
        ),
        (
            "Qwen--Qwen2-VL-7B-Instruct",
            r#"{"model_type":"qwen2_vl","vision_config":{"model_type":"qwen2_vl"}}"#,
        ),
        (
            "Qwen--Qwen3-VL-8B-Instruct",
            r#"{"model_type":"qwen3_vl","vision_config":{"model_type":"qwen3_vl"}}"#,
        ),
        (
            "mistralai--Pixtral-12B-2409",
            r#"{"model_type":"pixtral","vision_config":{"model_type":"pixtral"},"text_config":{"model_type":"mistral"}}"#,
        ),
        (
            "mistralai--Mistral-Small-3.1-24B-Instruct",
            r#"{"model_type":"mistral3","vision_config":{"model_type":"pixtral"},"text_config":{"model_type":"mistral"}}"#,
        ),
        (
            "llava-hf--llava-v1.6-mistral-7b-hf",
            r#"{"model_type":"llava_next","vision_config":{"model_type":"siglip_vision_model"},"text_config":{"model_type":"mistral"}}"#,
        ),
        (
            "google--gemma-3-12b-it",
            r#"{"model_type":"gemma3","vision_config":{"model_type":"siglip_vision_model"},"text_config":{"model_type":"gemma3_text"}}"#,
        ),
        (
            "custom--siglip2-llama-vlm",
            r#"{"model_type":"llama","vision_config":{"model_type":"siglip2_vision_model"}}"#,
        ),
    ] {
        let dir = tmp.path().join(repo_id);
        write_stub_hf_checkpoint(&dir, cfg)?;
        assert!(
            is_blueprint_vlm_checkpoint(&dir),
            "expected VLM for {repo_id}"
        );
        assert!(
            !is_blueprint_lm_checkpoint(&dir),
            "VLM {repo_id} must not also match text-only blueprint-lm"
        );
        let spec = registry
            .detect_with_hint("vlm-alias", repo_id, &dir)
            .with_context(|| format!("expected blueprint-vlm detection for {repo_id}"))?;
        assert_eq!(spec.id(), Some("vlm-alias"));
        assert_eq!(spec.family(), Some("blueprint-vlm"));
        spec.validate()?;
    }

    // Text-only gemma3 / mistral3 without vision_config still detect as blueprint-lm.
    for (repo_id, cfg) in [
        ("google--gemma-3-1b-text", r#"{"model_type":"gemma3"}"#),
        ("mistralai--mistral3-text", r#"{"model_type":"mistral3"}"#),
    ] {
        let dir = tmp.path().join(repo_id);
        write_stub_hf_checkpoint(&dir, cfg)?;
        assert!(!is_blueprint_vlm_checkpoint(&dir));
        assert!(is_blueprint_lm_checkpoint(&dir));
        let spec = registry.detect(repo_id, &dir).context("blueprint-lm")?;
        assert_eq!(spec.family(), Some("blueprint-lm"));
    }

    // Specialized flagship families are never shadowed even if they contain vision_config.
    for (dir_name, id, cfg, expected_family) in [
        #[cfg(feature = "gemma4")]
        (
            "google--gemma-4-E4B-it",
            "google--gemma-4-E4B-it",
            r#"{"model_type":"gemma4","vision_config":{"model_type":"siglip_vision_model"}}"#,
            "gemma4",
        ),
        #[cfg(feature = "qwen4")]
        (
            "qwen4-vl-check",
            "qwen4-vl-check",
            r#"{"model_type":"qwen4_moe","vision_config":{"model_type":"qwen3_vl"}}"#,
            "qwen4",
        ),
    ] {
        let dir = tmp.path().join(dir_name);
        write_stub_hf_checkpoint(&dir, cfg)?;
        assert!(!is_blueprint_vlm_checkpoint(&dir));
        let spec = registry.detect(id, &dir).context("specialized")?;
        assert_eq!(spec.family(), Some(expected_family));
    }

    Ok(())
}

#[tokio::test]
async fn blueprint_vlm_cpu_serves_multimodal_json_sse_ssrf_oversize_text_and_kv_quant() -> Result<()>
{
    let (tmp, state) = new_test_server_state("vlm-cpu")?;
    let qwen_dir = tmp.path().join("qwen2_5_vl_tiny");
    let pix_dir = tmp.path().join("pixtral_tiny");
    fs::create_dir_all(&qwen_dir)?;
    fs::create_dir_all(&pix_dir)?;
    write_synthetic_qwen2_5_vl_checkpoint(&qwen_dir)?;
    write_synthetic_pixtral_checkpoint(&pix_dir)?;

    let cpu = Arc::new(tensa::cpu::CpuContext::new());
    let bf16_engine =
        BlueprintVlmEngine::load_cpu(Arc::clone(&cpu), &qwen_dir, 128, KvQuantMode::Bf16)
            .map_err(|e| anyhow::anyhow!("load bf16 VLM failed: {e}"))?;
    let fp8_engine =
        BlueprintVlmEngine::load_cpu(Arc::clone(&cpu), &qwen_dir, 128, KvQuantMode::Fp8E4m3)
            .map_err(|e| anyhow::anyhow!("load fp8 VLM failed: {e}"))?;
    let rotq4_engine =
        BlueprintVlmEngine::load_cpu(Arc::clone(&cpu), &qwen_dir, 128, KvQuantMode::RotQ4)
            .map_err(|e| anyhow::anyhow!("load rotq4 VLM failed: {e}"))?;
    assert!(fp8_engine.kv_compression_ratio() > 1.5);
    assert!(rotq4_engine.kv_compression_ratio() > 2.2);
    assert!(fp8_engine.resident_bytes() < bf16_engine.resident_bytes());
    assert!(rotq4_engine.resident_bytes() < fp8_engine.resident_bytes());

    let metrics = Arc::new(BlueprintVlmMetrics::new());
    let exec = Arc::new(DirectBlueprintVlmExecutor::new(
        fp8_engine,
        Arc::clone(&metrics),
    ));
    let app = BlueprintVlmAppState::with_executor(
        "qwen2-5-vl-tiny".to_owned(),
        exec as Arc<dyn BlueprintVlmExecutor>,
        metrics,
        DEFAULT_BLUEPRINT_VLM_MAX_BODY_BYTES,
        tensa_server::ShutdownSignal::new(),
    );
    let router = build_platform_router(state.with_blueprint_vlm_chat(app));

    let img1_uri = make_png_data_uri(32, 32, 40, 120, 200)?;
    let img2_uri = make_png_data_uri(48, 32, 180, 60, 90)?;

    // 1. Single-image OpenAI /v1/chat/completions (JSON).
    let (st, body) = post_json_parsed_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen2-5-vl-tiny",
            "max_tokens": 4,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe image" },
                    { "type": "image_url", "image_url": { "url": img1_uri } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "single-image chat failed: {body}");
    assert_eq!(body["object"], "chat.completion");
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) >= 4);
    assert!(body["usage"]["completion_tokens"].as_u64().unwrap_or(0) >= 1);

    // 2. Multi-image OpenAI /v1/chat/completions (SSE streaming).
    let (st, sse_text) = post_json_text(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen2-5-vl-tiny",
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": true,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe two" },
                    { "type": "image_url", "image_url": { "url": img1_uri } },
                    { "type": "text", "text": "images" },
                    { "type": "image_url", "image_url": { "url": img2_uri } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "multi-image SSE failed: {sse_text}");
    assert!(
        sse_text.contains("chat.completion.chunk"),
        "missing SSE chunk: {sse_text}"
    );
    assert!(sse_text.contains("[DONE]"), "missing [DONE]: {sse_text}");

    // 3. Text-only fallback on VLM.
    let (st, text_body) = post_json_parsed_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen2-5-vl-tiny",
            "max_tokens": 3,
            "temperature": 0.0,
            "messages": [{ "role": "user", "content": "hello world" }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "text fallback failed: {text_body}");

    // 4. OpenAI /v1/responses + Anthropic /v1/messages multimodal endpoints.
    let (st, resp_body) = post_json_parsed_val(
        &router,
        "/v1/responses",
        json!({
            "model": "qwen2-5-vl-tiny",
            "max_output_tokens": 3,
            "temperature": 0.0,
            "input": [{
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "describe image" },
                    { "type": "input_image", "image_url": img1_uri }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "responses failed: {resp_body}");

    let raw_b64 = img1_uri
        .strip_prefix("data:image/png;base64,")
        .context("strip prefix")?;
    let (st, anth_body) = post_json_parsed_val(
        &router,
        "/v1/messages",
        json!({
            "model": "qwen2-5-vl-tiny",
            "max_tokens": 3,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe image" },
                    {
                        "type": "image",
                        "source": { "type": "base64", "media_type": "image/png", "data": raw_b64 }
                    }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "anthropic messages failed: {anth_body}");

    // 5. Security: SSRF remote URLs rejected with 400 Bad Request.
    for remote in [
        "http://169.254.169.254/latest/meta-data",
        "https://example.com/secret.png",
        "file:///etc/passwd",
        "ftp://internal.host/img.png",
        "data:text/html;base64,PGh0bWw+",
    ] {
        let (st, err_body) = post_json_parsed_val(
            &router,
            "/v1/chat/completions",
            json!({
                "model": "qwen2-5-vl-tiny",
                "max_tokens": 2,
                "messages": [{
                    "role": "user",
                    "content": [
                        { "type": "image_url", "image_url": { "url": remote } }
                    ]
                }]
            }),
        )
        .await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "SSRF URL {remote} must return 400, got {st}: {err_body}"
        );
    }

    // 6. Security: Oversized image (> 4096 edge) rejected with 400 Bad Request.
    let huge_png_uri = make_png_data_uri(4200, 8, 10, 20, 30)?;
    let (st, err_body) = post_json_parsed_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen2-5-vl-tiny",
            "max_tokens": 2,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": huge_png_uri } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "oversized image must return 400, got {st}: {err_body}"
    );

    // 7. Security: > 16 images in a single request rejected with 400 Bad Request.
    let parts: Vec<Value> = (0..17)
        .map(|_| json!({ "type": "image_url", "image_url": { "url": img1_uri } }))
        .collect();
    let (st, err_body) = post_json_parsed_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen2-5-vl-tiny",
            "max_tokens": 2,
            "messages": [{ "role": "user", "content": parts }]
        }),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "17 images must return 400, got {st}: {err_body}"
    );

    // 8. Pixtral VLM checkpoint under RotQ4 KV cache serves multimodal chat cleanly.
    let (_, pix_state) = new_test_server_state("pixtral-cpu")?;
    let pix_engine = BlueprintVlmEngine::load_cpu(cpu, &pix_dir, 128, KvQuantMode::RotQ4)
        .map_err(|e| anyhow::anyhow!("load pixtral rotq4 failed: {e}"))?;
    let pix_metrics = Arc::new(BlueprintVlmMetrics::new());
    let pix_exec = Arc::new(DirectBlueprintVlmExecutor::new(
        pix_engine,
        Arc::clone(&pix_metrics),
    ));
    let pix_app = BlueprintVlmAppState::with_executor(
        "pixtral-tiny".to_owned(),
        pix_exec as Arc<dyn BlueprintVlmExecutor>,
        pix_metrics,
        DEFAULT_BLUEPRINT_VLM_MAX_BODY_BYTES,
        tensa_server::ShutdownSignal::new(),
    );
    let pix_router = build_platform_router(pix_state.with_blueprint_vlm_chat(pix_app));
    let (st, pix_body) = post_json_parsed_val(
        &pix_router,
        "/v1/chat/completions",
        json!({
            "model": "pixtral-tiny",
            "max_tokens": 3,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe image" },
                    { "type": "image_url", "image_url": { "url": img1_uri } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pixtral multimodal failed: {pix_body}");
    Ok(())
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[tokio::test]
async fn full_host_gpu_e2e_serves_blueprint_vlm_and_exposes_kv_cache_mode() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let qwen_dir = tmp.path().join("qwen2_5_vl_gpu");
    let pix_dir = tmp.path().join("pixtral_gpu");
    fs::create_dir_all(&qwen_dir)?;
    fs::create_dir_all(&pix_dir)?;
    write_synthetic_qwen2_5_vl_checkpoint(&qwen_dir)?;
    write_synthetic_pixtral_checkpoint(&pix_dir)?;

    let registry = builtin_registry_with_kv_mode(KvCacheMode::Fp8E4m3);
    let qwen_spec = registry
        .detect_with_hint("qwen25-vl", "Qwen--Qwen2.5-VL-7B-Instruct", &qwen_dir)
        .context("detect qwen2_5_vl")?;
    assert_eq!(qwen_spec.family(), Some("blueprint-vlm"));
    let pix_spec = registry
        .detect_with_hint("pixtral-vlm", "mistralai--Pixtral-12B", &pix_dir)
        .context("detect pixtral")?;
    assert_eq!(pix_spec.family(), Some("blueprint-vlm"));

    let mut builder = TensaHost::builder()
        .data_dir(tmp.path().join("data"))
        .default_chat_model("qwen25-vl");
    for spec in [&qwen_spec, &pix_spec] {
        builder = registry.register_into_builder(builder, spec)?;
    }
    let host = match builder.build().await {
        Ok(host) => host,
        Err(err) if err.to_string().contains("no GPU device available") => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let router = host.router();

    // 1. GET /health exposes configured kvCacheMode.
    let (st, health) = get_json_parsed_val(&router, "/health").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        health["kvCacheMode"], "fp8",
        "health missing kvCacheMode: {health}"
    );

    // 2. Multimodal JSON + SSE through TensaHost on GPU.
    let img_uri = make_png_data_uri(32, 32, 90, 150, 210)?;
    let (st, chat_body) = post_json_parsed_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen25-vl",
            "max_tokens": 4,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe image" },
                    { "type": "image_url", "image_url": { "url": img_uri } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "GPU VLM chat failed: {chat_body}");

    // 3. GET /v1/models exposes runtimeMetadata.kvCacheMode == "fp8" on loaded model.
    let (st, models) = get_json_parsed_val(&router, "/v1/models").await;
    assert_eq!(st, StatusCode::OK);
    let data = models["data"].as_array().context("models data")?;
    let card = data
        .iter()
        .find(|m| m["id"] == "qwen25-vl" && m["owned_by"] == "blueprint-vlm")
        .context("qwen25-vl card missing")?;
    assert_eq!(
        card["tensa"]["runtimeMetadata"]["kvCacheMode"], "fp8",
        "runtimeMetadata missing kvCacheMode: {card}"
    );

    // 4. Pixtral VLM also serves multimodal chat cleanly through the same host.
    let (st, pix_body) = post_json_parsed_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "pixtral-vlm",
            "max_tokens": 3,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe image" },
                    { "type": "image_url", "image_url": { "url": img_uri } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "GPU Pixtral VLM chat failed: {pix_body}"
    );

    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn blueprint_vlm_continuous_batch_b8_multimodal_and_text_sse_prefix_cancel_parity()
-> Result<()> {
    use std::sync::atomic::AtomicBool;

    use tensa_model_kit::{BlueprintBatchConfig, SamplerConfig};
    use tensa_server_builtins::blueprint_lm::{
        BlueprintLmDelta, BlueprintLmGenerationOptions, BlueprintLmRole, BlueprintLmStreamEvent,
        BlueprintVlmChatInput, BlueprintVlmMessage, BlueprintVlmPart,
    };

    let tmp = tempfile::tempdir()?;
    let ckpt = tmp.path().join("qwen2_5_vl_batch");
    fs::create_dir_all(&ckpt)?;
    write_synthetic_qwen2_5_vl_checkpoint(&ckpt)?;

    let cpu = Arc::new(tensa::cpu::CpuContext::new());
    let mut ref_eng = BlueprintVlmEngine::load_cpu(Arc::clone(&cpu), &ckpt, 128, KvQuantMode::Bf16)
        .map_err(|e| anyhow::anyhow!(e))?;

    let img_a = make_png_data_uri(32, 32, 40, 120, 200)?;
    let img_b = make_png_data_uri(32, 32, 180, 70, 50)?;
    let shared_sys = "hello describe image world";

    // Mix 4 multimodal image requests and 4 shared-system text requests in one B=8 batch.
    let requests: Vec<(Vec<BlueprintVlmMessage>, usize)> = (0..8_usize)
        .map(|i| {
            let msgs = if i % 2 == 0 {
                let uri = if i % 4 == 0 { &img_a } else { &img_b };
                vec![BlueprintVlmMessage {
                    role: BlueprintLmRole::User,
                    parts: vec![
                        BlueprintVlmPart::Text(format!("describe image {i}")),
                        BlueprintVlmPart::ImageUri(uri.clone()),
                    ],
                }]
            } else {
                vec![
                    BlueprintVlmMessage::text(BlueprintLmRole::System, shared_sys),
                    BlueprintVlmMessage::text(
                        BlueprintLmRole::User,
                        format!("hello world two images {i}"),
                    ),
                ]
            };
            (msgs, 3 + (i % 4))
        })
        .collect();

    // B=1 exact greedy reference.
    let mut expected = Vec::with_capacity(requests.len());
    let no_cancel = AtomicBool::new(false);
    for (msgs, max_tok) in &requests {
        let opts = BlueprintLmGenerationOptions {
            max_tokens: *max_tok,
            sampler: SamplerConfig::default(),
            stop_sequences: Vec::new(),
            enable_thinking: false,
        };
        let res = ref_eng.generate_multimodal(msgs, &opts, &no_cancel, |_| {})?;
        expected.push(res.text);
    }

    let batch_eng = BlueprintVlmEngine::load_cpu(Arc::clone(&cpu), &ckpt, 128, KvQuantMode::Bf16)
        .map_err(|e| anyhow::anyhow!(e))?;
    let metrics = Arc::new(BlueprintVlmMetrics::new());
    let exec = Arc::new(
        DirectBlueprintVlmExecutor::try_new_with_batch_config(
            batch_eng,
            Arc::clone(&metrics),
            BlueprintBatchConfig::default()
                .with_max_num_seqs(8)
                .with_max_seq_len(128)
                .with_prefix_cache_capacity(16),
        )
        .map_err(|e| anyhow::anyhow!(e))?,
    );

    let mut handles = Vec::with_capacity(requests.len());
    for (i, (msgs, max_tok)) in requests.iter().cloned().enumerate() {
        let ex = Arc::clone(&exec);
        handles.push(tokio::spawn(async move {
            let mut rx = ex
                .generate_chat_stream(
                    BlueprintVlmChatInput {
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
                        return Err(anyhow::anyhow!("VLM stream {i} error: {e}"));
                    }
                }
            }
            let r = done.context("missing VLM Done event")?;
            assert_eq!(acc, r.text, "VLM streamed delta concat mismatch on req {i}");
            Ok::<_, anyhow::Error>((i, r))
        }));
    }

    let mut text_prefix_hit = false;
    for h in handles {
        let (i, r) = h.await??;
        assert_eq!(
            r.text, expected[i],
            "VLM B=8 greedy parity mismatch on req {i}"
        );
        if i % 2 == 1 && r.cached_prompt_tokens > 0 {
            text_prefix_hit = true;
        }
    }
    assert!(
        text_prefix_hit,
        "expected prefix cache hits on shared-system VLM text turns"
    );

    // Early client disconnect cancellation + zero-leak slot reclamation.
    let mut rx_drop = exec
        .generate_chat_stream(
            BlueprintVlmChatInput {
                messages: requests[0].0.clone(),
                options: BlueprintLmGenerationOptions {
                    max_tokens: 24,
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

    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
    while exec.active_slots() != 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(
        exec.active_slots(),
        0,
        "VLM KV slots leaked after early client disconnect: {:?}",
        exec.batch_stats()
    );
    Ok(())
}
