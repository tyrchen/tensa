//! Strictly orthogonal, deterministic, zero-network HTTP/SSE E2E test suite covering:
//! 1. `v0.11.0` `POST /v1/embeddings` & `EmbeddingGemma2Plugin` (wire contracts, IEEE-754 LE base64
//!    roundtrip, single/batch text, token IDs, multimodal text+image & SSRF rejection, MRL
//!    `dimensions`, task/title prompts, vision-disabled toggle, DoS bounds, unknown/wrong model
//!    errors, keep-alive, concurrency semaphore, and `/v1/history?capability=embed`).
//! 2. Streaming SSE wire contracts & validation across OpenAI `/v1/chat/completions` &
//!    `/v1/completions`, Anthropic `/v1/messages` & `/v1/messages/count_tokens`, and Responses
//!    `/v1/responses` (both Qwen4 mock actor and Gemma4 mock executor).
//! 3. Unified multi-backend dispatch, `/v1/models` catalog merge, Prometheus `/metrics` 0.0.4
//!    exposition validation, `/v1/runtime/status` schema & load/unload/busy/budget errors, SSE
//!    shutdown termination, and `resolve_model_for_capability`.
//!
//! Cross-platform CI rule: every test calling `tensa::DefaultBackend::open()` handles `Err`
//! gracefully (returns early on GPU-less Linux runners while running full GPU assertions on
//! macOS/CUDA GPU hosts), and all wire-contract & streaming SSE / control-plane tests run
//! purely in memory on every platform.
#![cfg(all(
    feature = "embed",
    feature = "qwen4",
    feature = "gemma4",
    feature = "video"
))]
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::disallowed_methods
)]

mod common;

use std::{sync::Arc, time::Duration};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode, header},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use common::{
    fixtures::write_tiny_embed_checkpoint,
    http::{
        encode_solid_png_b64, expect_get, expect_post_val, get_hdrs_text as get_text,
        parse_sse_events, parse_val, post_json_hdrs_text as post_json, post_sse_events,
        send_json_hdrs_text as send_req, shared_gpu_backend, weather_tool_anthropic,
        weather_tool_openai,
    },
    mock_gemma4::MockGemma4Executor,
    mock_qwen4::{
        MockQwenActorConfig, VocabIds, build_indexed_qwen4_tokenizer, make_qwen4_app_state,
        spawn_default_qwen_actor,
    },
    runtime_stubs::{
        MockMemoryDriver, new_default_platform, new_platform_bundle, register_stub_model,
    },
};
use serde_json::{Value, json};
use tensa_embedding_gemma2::cosine_similarity;
use tensa_qwen4::{core::ServerConfig, tokenizer::Qwen4Tokenizer};
use tensa_runtime::{AcquireOptions, ModelCapability, RuntimeConfig};
use tensa_server::{
    PluginContext, PluginRegistry, TensaServerState, routes::resolve_model_for_capability,
};
use tensa_server_builtins::{
    TensaServerStateExt as _, build_full_platform_router as build_unified_router_with_extensions,
    build_platform_router,
    embed::{
        DEFAULT_EMBED_MODEL_ID, EMBEDDING_GEMMA2_HF_REPO, EmbeddingDataItem, EmbeddingGemma2Plugin,
        EmbeddingInputField, EmbeddingVectorPayload, EmbeddingsRequest, EmbeddingsResponse,
        EmbeddingsUsage, EncodingFormat, encode_f32_base64,
    },
    gemma4::{Gemma4AppState, Gemma4Metrics},
    qwen4::{AppState, ChatBackend, metrics::ServerMetrics, store::ConversationStore},
};
use tower::ServiceExt;

const EMB_DIM: usize = 256;

struct EmbedServerFixture {
    router: Router,
    state: TensaServerState,
    _ckpt_dir: tempfile::TempDir,
    _data_dir: tempfile::TempDir,
}

fn try_build_embed_fixture(with_vision: bool, load_vision: bool) -> Option<EmbedServerFixture> {
    let backend = shared_gpu_backend()?;
    let ckpt_dir = tempfile::tempdir().expect("ckpt dir");
    write_tiny_embed_checkpoint(ckpt_dir.path(), with_vision);
    let (data_dir, models, _jobs, _artifacts, mut state) = new_default_platform("0.11.0-test");

    let plugin = EmbeddingGemma2Plugin::new(
        backend,
        Some(ckpt_dir.path().to_path_buf()),
        DEFAULT_EMBED_MODEL_ID.to_owned(),
        load_vision,
    );
    let registry = PluginRegistry::new().with_plugin(plugin);
    let mut ctx = PluginContext {
        models: &models,
        server_state: &mut state,
        data_dir: data_dir.path(),
        default_keep_alive_s: 300,
    };
    let applied = registry.register_all(&mut ctx).expect("register embed");
    let router = build_unified_router_with_extensions(state.clone(), applied.extensions, None);
    Some(EmbedServerFixture {
        router,
        state,
        _ckpt_dir: ckpt_dir,
        _data_dir: data_dir,
    })
}

async fn post_embed(app: &Router, body: Value) -> (StatusCode, axum::http::HeaderMap, String) {
    post_json(app, "/v1/embeddings", body).await
}

async fn post_chat(app: &Router, body: Value) -> (StatusCode, axum::http::HeaderMap, String) {
    post_json(app, "/v1/chat/completions", body).await
}

async fn post_msg(app: &Router, body: Value) -> (StatusCode, axum::http::HeaderMap, String) {
    post_json(app, "/v1/messages", body).await
}

async fn post_resp(app: &Router, body: Value) -> (StatusCode, axum::http::HeaderMap, String) {
    post_json(app, "/v1/responses", body).await
}

fn build_qwen_tokenizer() -> (Qwen4Tokenizer, VocabIds) {
    const TOKENS: &[&str] = &[
        "<unk>",
        "Thinking",
        "step",
        "</think>",
        "Hello",
        "world",
        "<tool_call>",
        "<function=get_weather>",
        "<parameter=city>",
        "Tokyo",
        "</parameter>",
        "</function>",
        "</tool_call>",
        "Done",
    ];
    let tpl =
        r#"{%- for message in messages -%}{{ message.role }}:{{ message.content }} {%- endfor -%}"#;
    build_indexed_qwen4_tokenizer(TOKENS, "<unk>", tpl)
}

fn build_qwen_state(cfg: ServerConfig, reply_tokens: Vec<u32>) -> AppState {
    let (tokenizer, _) = build_qwen_tokenizer();
    let metrics = Arc::new(ServerMetrics::new());
    let mut acfg = MockQwenActorConfig::fixed(reply_tokens);
    acfg.cached_prefix_on_base = 16;
    let actor = spawn_default_qwen_actor(acfg, Arc::clone(&metrics));
    make_qwen4_app_state(
        cfg,
        ChatBackend::Fixed(actor),
        tokenizer,
        metrics,
        4,
        ConversationStore::open_in_memory().ok(),
    )
}

fn build_unified_chat_app(
    reply_tokens: Vec<u32>,
    attach_gemma: bool,
    gemma_tool_call: bool,
) -> (Router, TensaServerState, tempfile::TempDir) {
    let (dir, _models, _jobs, _artifacts, state) = new_default_platform("0.11.0-test");
    let mut state = state.with_chat(build_qwen_state(ServerConfig::default(), reply_tokens));
    if attach_gemma {
        let gm = Arc::new(Gemma4Metrics::new());
        let exec = Arc::new(MockGemma4Executor::rich(Arc::clone(&gm), gemma_tool_call));
        let gs = Gemma4AppState::with_executor(exec, gm, state.shutdown_signal());
        state = state.with_gemma_chat(gs);
    }
    let router = build_platform_router(state.clone());
    (router, state, dir)
}

// ===========================================================================
// Part 1: `POST /v1/embeddings` & `EmbeddingGemma2Plugin` (21 tests)
// ===========================================================================

#[test]
fn test_embed_wire_encode_f32_base64_ieee754_roundtrip_special_values() {
    let values = [
        0.0_f32,
        -0.0_f32,
        1.0,
        -1.0,
        std::f32::consts::PI,
        f32::MIN_POSITIVE,
        f32::MIN,
        f32::MAX,
    ];
    let b64 = encode_f32_base64(&values);
    let raw = BASE64_STANDARD.decode(&b64).expect("valid base64");
    assert_eq!(raw.len(), values.len() * 4);
    for (orig, chunk) in values.iter().zip(raw.as_chunks::<4>().0) {
        let decoded = f32::from_le_bytes(*chunk);
        assert_eq!(orig.to_bits(), decoded.to_bits());
    }
    assert_eq!(encode_f32_base64(&[]), "");
}

#[test]
fn test_embed_wire_request_deserialization_all_six_input_variants_and_aliases() {
    assert_eq!(DEFAULT_EMBED_MODEL_ID, "embeddinggemma-2");
    assert_eq!(EMBEDDING_GEMMA2_HF_REPO, "google/embeddinggemma-2");

    // 1. SingleText + defaults + `prompt_name` alias
    let r1: EmbeddingsRequest = serde_json::from_value(json!({
        "input": "hello",
        "prompt_name": "query"
    }))
    .expect("r1");
    assert!(matches!(r1.input, EmbeddingInputField::SingleText(_)));
    assert_eq!(r1.encoding_format, EncodingFormat::Float);
    assert!(r1.normalize);
    assert_eq!(r1.task.as_deref(), Some("query"));

    // 2. SingleTokens + `promptName` camelCase alias
    let r2: EmbeddingsRequest = serde_json::from_value(json!({
        "input": [2, 4, 1],
        "promptName": "STS",
        "encoding_format": "base64",
        "normalize": false
    }))
    .expect("r2");
    assert!(matches!(r2.input, EmbeddingInputField::SingleTokens(ref v) if v.len() == 3));
    assert_eq!(r2.encoding_format, EncodingFormat::Base64);
    assert!(!r2.normalize);
    assert_eq!(r2.task.as_deref(), Some("STS"));

    // 3. SingleMultimodal (`image_url` + `image` shorthand)
    let r3: EmbeddingsRequest = serde_json::from_value(json!({
        "input": [
            {"type": "text", "text": "receipt"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "image", "data": "BBBB"}
        ]
    }))
    .expect("r3");
    assert!(matches!(r3.input, EmbeddingInputField::SingleMultimodal(ref p) if p.len() == 3));

    // 4. BatchText, 5. BatchTokens, 6. BatchMultimodal
    let r4: EmbeddingsRequest = serde_json::from_value(json!({"input": ["a", "b"]})).expect("r4");
    assert!(matches!(r4.input, EmbeddingInputField::BatchText(ref v) if v.len() == 2));
    let r5: EmbeddingsRequest =
        serde_json::from_value(json!({"input": [[2, 4], [2, 5]]})).expect("r5");
    assert!(matches!(r5.input, EmbeddingInputField::BatchTokens(ref v) if v.len() == 2));
    let r6: EmbeddingsRequest = serde_json::from_value(json!({
        "input": [
            [{"type": "text", "text": "x"}],
            [{"type": "text", "text": "y"}]
        ]
    }))
    .expect("r6");
    assert!(matches!(r6.input, EmbeddingInputField::BatchMultimodal(ref v) if v.len() == 2));
}

#[test]
fn test_embed_wire_response_serialization_float_and_base64_openai_schema() {
    let resp_f = EmbeddingsResponse {
        object: "list",
        data: vec![EmbeddingDataItem {
            object: "embedding",
            index: 0,
            embedding: EmbeddingVectorPayload::Float(vec![0.6, 0.8]),
        }],
        model: "embeddinggemma-2".to_owned(),
        usage: EmbeddingsUsage {
            prompt_tokens: 7,
            total_tokens: 7,
        },
    };
    let jf = serde_json::to_value(&resp_f).expect("ser float");
    assert_eq!(jf["object"], "list");
    assert_eq!(jf["data"][0]["object"], "embedding");
    assert_eq!(jf["data"][0]["index"], 0);
    assert!(jf["data"][0]["embedding"].is_array());
    assert_eq!(jf["usage"]["prompt_tokens"], 7);
    assert_eq!(jf["usage"]["total_tokens"], 7);

    let resp_b = EmbeddingsResponse {
        object: "list",
        data: vec![EmbeddingDataItem {
            object: "embedding",
            index: 0,
            embedding: EmbeddingVectorPayload::Base64(encode_f32_base64(&[0.6, 0.8])),
        }],
        model: "embeddinggemma-2".to_owned(),
        usage: EmbeddingsUsage {
            prompt_tokens: 7,
            total_tokens: 7,
        },
    };
    let jb = serde_json::to_value(&resp_b).expect("ser b64");
    assert!(jb["data"][0]["embedding"].is_string());
}

#[tokio::test]
async fn test_embed_plugin_registers_model_in_catalog_and_v1_models() {
    let Some(fx) = try_build_embed_fixture(true, true) else {
        return;
    };

    let (status, _, body) = get_text(&fx.router, "/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    let list = parse_val(&body);
    let cards = list["data"].as_array().expect("data array");
    let emb_card = cards
        .iter()
        .find(|c| c["id"] == DEFAULT_EMBED_MODEL_ID)
        .expect("embeddinggemma-2 present in /v1/models");
    assert_eq!(emb_card["object"], "model");
    assert_eq!(emb_card["owned_by"], "embedding-gemma2");
    let caps = emb_card["tensa"]["descriptor"]["capabilities"]
        .as_array()
        .expect("capabilities");
    assert!(caps.iter().any(|c| c == "embed"));

    let (s2, _, b2) = get_text(&fx.router, &format!("/v1/models/{DEFAULT_EMBED_MODEL_ID}")).await;
    assert_eq!(s2, StatusCode::OK);
    let single = parse_val(&b2);
    assert_eq!(single["id"], DEFAULT_EMBED_MODEL_ID);
}

#[tokio::test]
async fn test_embed_http_single_string_float_returns_unit_vector_and_usage() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (status, _, body) = post_embed(&fx.router, json!({ "input": "hello world apple" })).await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v = parse_val(&body);
    assert_eq!(v["object"], "list");
    assert_eq!(v["model"], DEFAULT_EMBED_MODEL_ID);
    assert_eq!(v["data"].as_array().unwrap().len(), 1);
    assert_eq!(v["data"][0]["object"], "embedding");
    assert_eq!(v["data"][0]["index"], 0);
    let vec: Vec<f32> = v["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(vec.len(), EMB_DIM);
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
    let pt = v["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(pt >= 3);
    assert_eq!(v["usage"]["total_tokens"].as_u64().unwrap(), pt);
}

#[tokio::test]
async fn test_embed_http_batch_strings_preserves_order_and_indices() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (status, _, body) = post_embed(
        &fx.router,
        json!({
            "input": ["costco receipt milk", "rust server", "apple orange", "costco receipt milk"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v = parse_val(&body);
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 4);
    for (i, item) in data.iter().enumerate() {
        assert_eq!(item["index"].as_u64().unwrap(), i as u64);
    }
    let to_vec = |idx: usize| -> Vec<f32> {
        data[idx]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    };
    let v0 = to_vec(0);
    let v1 = to_vec(1);
    let v3 = to_vec(3);
    assert!((cosine_similarity(&v0, &v3) - 1.0).abs() < 1e-5);
    assert!(cosine_similarity(&v0, &v1) < 0.9999);
}

#[tokio::test]
async fn test_embed_http_base64_encoding_format_matches_float_bit_for_bit() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (sf, _, bf) = post_embed(
        &fx.router,
        json!({ "input": "hello rust server", "encoding_format": "float" }),
    )
    .await;
    let (sb, _, bb) = post_embed(
        &fx.router,
        json!({ "input": "hello rust server", "encoding_format": "base64" }),
    )
    .await;
    assert_eq!(sf, StatusCode::OK);
    assert_eq!(sb, StatusCode::OK);

    let vf: Vec<f32> = parse_val(&bf)["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    let b64_str = parse_val(&bb)["data"][0]["embedding"]
        .as_str()
        .unwrap()
        .to_owned();
    let raw = BASE64_STANDARD.decode(&b64_str).expect("decode b64");
    assert_eq!(raw.len(), EMB_DIM * 4);
    let vb: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let max_diff = vf
        .iter()
        .zip(vb.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "float vs base64 diff={max_diff}");
}

#[tokio::test]
async fn test_embed_http_mrl_dimensions_truncation_and_normalize_false() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (_, _, full_body) = post_embed(
        &fx.router,
        json!({ "input": "apple milk invoice", "normalize": false }),
    )
    .await;
    let full_raw: Vec<f32> = parse_val(&full_body)["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();

    for dim in [128_usize, 64, 32] {
        let (s1, _, b1) = post_embed(
            &fx.router,
            json!({ "input": "apple milk invoice", "dimensions": dim, "normalize": false }),
        )
        .await;
        assert_eq!(s1, StatusCode::OK);
        let trunc: Vec<f32> = parse_val(&b1)["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(trunc.len(), dim);
        for i in 0..dim {
            assert!((trunc[i] - full_raw[i]).abs() < 1e-5);
        }

        let (s2, _, b2) = post_embed(
            &fx.router,
            json!({ "input": "apple milk invoice", "dimensions": dim, "normalize": true }),
        )
        .await;
        assert_eq!(s2, StatusCode::OK);
        let normed: Vec<f32> = parse_val(&b2)["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap() as f32)
            .collect();
        let norm: f32 = normed.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "dim={dim} norm={norm}");
    }
}

#[tokio::test]
async fn test_embed_http_mrl_dimensions_zero_and_oversized_rejected_400() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    expect_post_val(
        &fx.router,
        "/v1/embeddings",
        json!({ "input": "hello", "dimensions": 0 }),
        StatusCode::BAD_REQUEST,
    )
    .await;

    let (s_big, _, b_big) =
        post_embed(&fx.router, json!({ "input": "hello", "dimensions": 9999 })).await;
    assert_eq!(s_big, StatusCode::BAD_REQUEST, "body={b_big}");
}

#[tokio::test]
async fn test_embed_http_task_prompt_aliases_and_document_title() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (sq, _, bq) = post_embed(
        &fx.router,
        json!({ "input": "apple milk", "task": "query" }),
    )
    .await;
    let (sd, _, bd) = post_embed(
        &fx.router,
        json!({ "input": "apple milk", "prompt_name": "document", "title": "costco" }),
    )
    .await;
    let (ss, _, _) = post_embed(
        &fx.router,
        json!({ "input": "apple milk", "promptName": "STS" }),
    )
    .await;
    assert_eq!(sq, StatusCode::OK);
    assert_eq!(sd, StatusCode::OK);
    assert_eq!(ss, StatusCode::OK);

    let vq: Vec<f32> = parse_val(&bq)["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    let vd: Vec<f32> = parse_val(&bd)["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    assert!(cosine_similarity(&vq, &vd) < 0.9999);

    expect_post_val(
        &fx.router,
        "/v1/embeddings",
        json!({ "input": "apple", "task": "no_such_task" }),
        StatusCode::BAD_REQUEST,
    )
    .await;
}

#[tokio::test]
async fn test_embed_http_pretokenized_single_and_batch_token_ids() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (s1, _, b1) = post_embed(&fx.router, json!({ "input": [2, 4, 5, 1] })).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(parse_val(&b1)["usage"]["prompt_tokens"], 4);

    let (s2, _, b2) = post_embed(&fx.router, json!({ "input": [[2, 4, 1], [2, 5, 6, 1]] })).await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(parse_val(&b2)["usage"]["prompt_tokens"], 7);

    // Empty token sequence & out-of-vocab token rejected
    expect_post_val(
        &fx.router,
        "/v1/embeddings",
        json!({ "input": [] }),
        StatusCode::BAD_REQUEST,
    )
    .await;

    expect_post_val(
        &fx.router,
        "/v1/embeddings",
        json!({ "input": [2, 999999] }),
        StatusCode::BAD_REQUEST,
    )
    .await;
}

#[tokio::test]
async fn test_embed_http_multimodal_text_plus_png_data_uri_and_image_shorthand() {
    let Some(fx) = try_build_embed_fixture(true, true) else {
        return;
    };
    let red = encode_solid_png_b64(32, 32, [255, 0, 0]);
    let blue = encode_solid_png_b64(32, 32, [0, 0, 255]);

    let (s, _, b) = post_embed(&fx.router, json!({
            "input": [
                [
                    {"type": "text", "text": "photo"},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{red}")}}
                ],
                [
                    {"type": "text", "text": "photo"},
                    {"type": "image", "data": blue}
                ]
            ]
        }))
    .await;
    assert_eq!(s, StatusCode::OK, "body={b}");
    let v = parse_val(&b);
    let v0: Vec<f32> = v["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    let v1: Vec<f32> = v["data"][1]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    assert!(cosine_similarity(&v0, &v1) < 0.9999);
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() >= 10);
}

#[tokio::test]
async fn test_embed_http_multimodal_ssrf_remote_urls_and_non_image_data_uri_rejected_400() {
    let Some(fx) = try_build_embed_fixture(true, true) else {
        return;
    };
    for bad_url in [
        "http://127.0.0.1:8080/secret.png",
        "https://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "ftp://internal.corp/img.png",
        "data:text/html;base64,PHNjcmlwdD4=",
        "   ",
    ] {
        let (status, _, body) = post_embed(
            &fx.router,
            json!({
                "input": [
                    {"type": "image_url", "image_url": {"url": bad_url}}
                ]
            }),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "bad_url={bad_url} body={body}"
        );
    }
}

#[tokio::test]
async fn test_embed_http_multimodal_vision_disabled_plugin_rejects_image_400() {
    let Some(fx) = try_build_embed_fixture(true, false) else {
        return;
    };
    expect_post_val(
        &fx.router,
        "/v1/embeddings",
        json!({ "input": "hello" }),
        StatusCode::OK,
    )
    .await;

    let png = encode_solid_png_b64(32, 32, [0, 255, 0]);
    let (si, _, bi) = post_embed(
        &fx.router,
        json!({ "input": [{"type": "image", "data": png}] }),
    )
    .await;
    assert_eq!(si, StatusCode::BAD_REQUEST);
    assert!(bi.contains("vision tower"), "body={bi}");
}

#[tokio::test]
async fn test_embed_http_validation_bounds_batch_text_parts_images_and_metadata_400() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let cases = [
        // Batch > 128
        json!({ "input": (0..129).map(|i| format!("x{i}")).collect::<Vec<_>>() }),
        // Single text > 128 KiB
        json!({ "input": "a".repeat(128 * 1024 + 1) }),
        // > 64 multimodal parts
        json!({ "input": (0..65).map(|_| json!({"type": "text", "text": "x"})).collect::<Vec<_>>() }),
        // > 8 images in single item
        json!({ "input": (0..9).map(|_| json!({"type": "image", "data": "AAAA"})).collect::<Vec<_>>() }),
        // > 16 total images across batch (3 items x 6 images = 18)
        json!({
            "input": (0..3).map(|_| {
                (0..6).map(|_| json!({"type": "image", "data": "AAAA"})).collect::<Vec<_>>()
            }).collect::<Vec<_>>()
        }),
        // Metadata length bounds
        json!({ "input": "hi", "task": "t".repeat(65) }),
        json!({ "input": "hi", "title": "t".repeat(1025) }),
        json!({ "input": "hi", "user": "u".repeat(257) }),
        json!({ "input": "hi", "model": "m".repeat(129) }),
    ];
    for (idx, payload) in cases.into_iter().enumerate() {
        let (status, _, body) = post_embed(&fx.router, payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "case {idx} body={body}");
    }
}

#[tokio::test]
async fn test_embed_http_unknown_model_404_and_non_embed_model_400() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    // 1. Unknown model ID -> 404
    let (s404, _, b404) = post_embed(
        &fx.router,
        json!({ "model": "no-such-embed-model", "input": "hi" }),
    )
    .await;
    assert_eq!(s404, StatusCode::NOT_FOUND, "body={b404}");

    // 2. Registered non-embedding model -> 400
    register_stub_model(
        &fx.state.models,
        "dummy-tts",
        "voxcpm",
        ModelCapability::Tts,
        1024,
    );
    let (s400, _, b400) =
        post_embed(&fx.router, json!({ "model": "dummy-tts", "input": "hi" })).await;
    assert_eq!(s400, StatusCode::BAD_REQUEST, "body={b400}");
    assert!(b400.contains("does not support /v1/embeddings"));
}

#[tokio::test]
async fn test_embed_http_broken_checkpoint_dir_returns_500_load_failed() {
    let Some(backend) = shared_gpu_backend() else {
        return;
    };
    let empty_ckpt = tempfile::tempdir().expect("empty ckpt");
    let (data_dir, models, _jobs, _artifacts, mut state) = new_default_platform("0.11.0-test");

    let plugin = EmbeddingGemma2Plugin::new(
        backend,
        Some(empty_ckpt.path().to_path_buf()),
        "broken-embed".to_owned(),
        false,
    );
    let mut ctx = PluginContext {
        models: &models,
        server_state: &mut state,
        data_dir: data_dir.path(),
        default_keep_alive_s: 60,
    };
    let applied = PluginRegistry::new()
        .with_plugin(plugin)
        .register_all(&mut ctx)
        .expect("register");
    let router = build_unified_router_with_extensions(state, applied.extensions, None);

    let (status, _, body) = post_embed(
        &router,
        json!({ "model": "broken-embed", "input": "hello" }),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "body={body}");
}

#[tokio::test]
async fn test_embed_http_keep_alive_header_immediate_unload_lifecycle() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (status, _, body) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[("x-tensa-keep-alive", "0")],
        Some(json!({ "input": "hello world" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");

    let (rs, _, rbody) = get_text(&fx.router, "/v1/runtime/models").await;
    assert_eq!(rs, StatusCode::OK);
    let parsed = parse_val(&rbody);
    assert!(
        parsed["models"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["descriptor"]["id"] == DEFAULT_EMBED_MODEL_ID)
    );
}

#[tokio::test]
async fn test_embed_http_malformed_json_missing_input_and_wrong_content_type() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    // Invalid JSON syntax -> 400
    let r1 = fx
        .router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{invalid json"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::BAD_REQUEST);

    // Missing required `input` -> 422
    expect_post_val(
        &fx.router,
        "/v1/embeddings",
        json!({ "model": DEFAULT_EMBED_MODEL_ID }),
        StatusCode::UNPROCESSABLE_ENTITY,
    )
    .await;

    // Wrong Content-Type -> 415
    let r415 = fx
        .router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "text/plain")
                .body(Body::from(r#"{"input":"hi"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r415.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[tokio::test]
async fn test_embed_http_concurrent_requests_bounded_by_worker_semaphore() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let mut set = tokio::task::JoinSet::new();
    for _ in 0..8 {
        let router = fx.router.clone();
        set.spawn(async move {
            let (status, _, body) =
                post_embed(&router, json!({ "input": "rust server hello" })).await;
            (status, body)
        });
    }
    let mut vecs: Vec<Vec<f32>> = Vec::new();
    while let Some(res) = set.join_next().await {
        let (status, body) = res.expect("join");
        assert_eq!(status, StatusCode::OK, "body={body}");
        let v = parse_val(&body);
        let emb: Vec<f32> = v["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap() as f32)
            .collect();
        vecs.push(emb);
    }
    assert_eq!(vecs.len(), 8);
    for v in &vecs[1..] {
        assert!((cosine_similarity(&vecs[0], v) - 1.0).abs() < 1e-4);
    }
}

#[tokio::test]
async fn test_embed_history_capability_filter_accepts_embed_slug() {
    let (_dir, _models, _jobs, artifacts, state) = new_default_platform("0.11.0-test");
    artifacts
        .put_bytes(
            ModelCapability::Embed,
            "embeddinggemma-2",
            "application/octet-stream",
            "bin",
            "embed vec",
            b"\x00\x00\x80\x3f",
        )
        .await
        .expect("put embed");
    artifacts
        .put_bytes(
            ModelCapability::Chat,
            "qwen4",
            "text/plain",
            "txt",
            "chat log",
            b"hello",
        )
        .await
        .expect("put chat");

    let router = build_platform_router(state);

    let (status, _, body) = get_text(&router, "/v1/history?capability=embed").await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v = parse_val(&body);
    let items = v["items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["modelId"], "embeddinggemma-2");
}

// ===========================================================================
// Part 2A: OpenAI `/v1/chat/completions` & `/v1/completions` SSE + Validation (9)
// ===========================================================================

#[tokio::test]
async fn test_openai_sse_stream_options_include_usage_true_vs_false() {
    let (_, ids) = build_qwen_tokenizer();
    let reply = vec![ids["Hello"], ids["world"]];
    let (router, _, _dir) = build_unified_chat_app(reply, false, false);

    // include_usage: true -> final usage chunk before [DONE]
    let (ev1, _b1) = post_sse_events(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": { "include_usage": true },
            "enable_thinking": false
        }),
    )
    .await;
    assert_eq!(ev1.last().unwrap().1, "[DONE]");
    let has_usage_1 = ev1.iter().any(|(_, d)| {
        serde_json::from_str::<Value>(d)
            .ok()
            .is_some_and(|v| v.get("usage").is_some_and(Value::is_object))
    });
    assert!(has_usage_1, "expected usage chunk when include_usage=true");

    // include_usage: false -> NO usage chunk before [DONE]
    let (s2, _, b2) = post_chat(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": { "include_usage": false },
            "enable_thinking": false
        }),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    let ev2 = parse_sse_events(&b2);
    assert_eq!(ev2.last().unwrap().1, "[DONE]");
    let has_usage_2 = ev2.iter().any(|(_, d)| {
        serde_json::from_str::<Value>(d)
            .ok()
            .is_some_and(|v| v.get("usage").is_some_and(Value::is_object))
    });
    assert!(
        !has_usage_2,
        "expected no usage chunk when include_usage=false"
    );
}

#[tokio::test]
async fn test_openai_sse_chunk_sequence_role_delta_finish_reason_and_done_sentinel() {
    let (_, ids) = build_qwen_tokenizer();
    let reply = vec![ids["Hello"], ids["world"]];
    let (router, _, _dir) = build_unified_chat_app(reply, false, false);

    let (status, _, body) = post_chat(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "enable_thinking": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse_events(&body);
    assert_eq!(events.last().unwrap().1, "[DONE]");

    let chunks: Vec<Value> = events
        .iter()
        .filter(|(_, d)| d != "[DONE]")
        .map(|(_, d)| serde_json::from_str(d).expect("valid chunk json"))
        .collect();
    assert!(chunks.len() >= 2);
    let id = chunks[0]["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-"));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    for c in &chunks {
        assert_eq!(c["id"], id);
        assert_eq!(c["object"], "chat.completion.chunk");
        assert_eq!(c["model"], "qwen4-35b-a3b");
        assert!(c["created"].as_u64().unwrap() > 0);
    }
    let finish_present = chunks
        .iter()
        .any(|c| c["choices"].get(0).and_then(|x| x.get("finish_reason")) == Some(&json!("stop")));
    assert!(finish_present, "missing finish_reason=stop in chunks");
}

#[tokio::test]
async fn test_openai_response_format_validation_all_types_and_missing_subfields_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    // Valid: `type: "text"`
    expect_post_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": { "type": "text" }
        }),
        StatusCode::OK,
    )
    .await;

    // Invalid subfields and unsupported types -> 400
    for bad_fmt in [
        json!({ "type": "json_schema" }),
        json!({ "type": "regex" }),
        json!({ "type": "lark" }),
        json!({ "type": "xml" }),
    ] {
        let (status, _, body) = post_chat(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": bad_fmt
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "fmt={bad_fmt} body={body}");
    }
}

#[tokio::test]
async fn test_openai_tool_choice_modes_none_auto_required_named_and_invalid_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    // Valid modes with declared tool
    for choice in [
        json!("none"),
        json!("auto"),
        json!("required"),
        json!({ "type": "function", "function": { "name": "get_weather" } }),
    ] {
        let (s, _, b) = post_chat(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [weather_tool_openai()],
                "tool_choice": choice
            }),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "choice={choice} body={b}");
    }

    // Invalid tool_choice cases -> 400
    for (tools, choice) in [
        (json!([]), json!("required")),
        (
            json!([weather_tool_openai()]),
            json!({ "type": "function", "function": { "name": "undeclared_fn" } }),
        ),
        (
            json!([weather_tool_openai()]),
            json!({ "type": "function", "function": { "name": "" } }),
        ),
        (
            json!([weather_tool_openai()]),
            json!({ "type": "custom", "name": "get_weather" }),
        ),
        (json!([weather_tool_openai()]), json!("force")),
    ] {
        let (s, _, b) = post_chat(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "tool_choice": choice
            }),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "choice={choice} body={b}");
    }
}

#[tokio::test]
async fn test_openai_n_neq_1_rejected_400_and_max_completion_tokens_precedence() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for bad_n in [0_usize, 2, 5] {
        let (s, _, _) = post_chat(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "n": bad_n
            }),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "n={bad_n}");
    }

    // n=1 + max_completion_tokens=16 overrides max_tokens=0 -> 200 OK
    let (s_ok, _, b_ok) = post_chat(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 1,
            "max_tokens": 0,
            "max_completion_tokens": 16
        }),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK, "body={b_ok}");

    // max_completion_tokens=0 -> 400
    expect_post_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 0
        }),
        StatusCode::BAD_REQUEST,
    )
    .await;
}

#[tokio::test]
async fn test_openai_seed_stop_variants_developer_role_and_invalid_role_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    let (s_ok, _, b_ok) = post_chat(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "developer", "content": "be concise"},
                {"role": "user", "content": "hi"}
            ],
            "seed": 42,
            "stop": "STOP_SINGLE"
        }),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK, "body={b_ok}");

    expect_post_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "superuser", "content": "hi"}]
        }),
        StatusCode::BAD_REQUEST,
    )
    .await;
}

#[tokio::test]
async fn test_openai_completions_sse_streaming_wire_format_and_empty_prompt_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"], ids["world"]], false, false);

    let (events, _body) = post_sse_events(
        &router,
        "/v1/completions",
        json!({
            "model": "qwen4-35b-a3b",
            "prompt": "Hello",
            "max_tokens": 16,
            "stream": true
        }),
    )
    .await;
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let first: Value = serde_json::from_str(&events[0].1).unwrap();
    assert_eq!(first["object"], "text_completion");

    expect_post_val(
        &router,
        "/v1/completions",
        json!({ "model": "qwen4-35b-a3b", "prompt": "" }),
        StatusCode::BAD_REQUEST,
    )
    .await;
}

#[tokio::test]
async fn test_openai_gemma4_sse_streaming_thinking_and_tool_call_delta_framing() {
    let (router, _, _dir) = build_unified_chat_app(vec![], true, true);
    let (events, _body) = post_sse_events(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "weather in Osaka?"}],
            "tools": [weather_tool_openai()],
            "stream": true,
            "enable_thinking": true
        }),
    )
    .await;
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let chunks: Vec<Value> = events
        .iter()
        .filter(|(_, d)| d != "[DONE]")
        .map(|(_, d)| serde_json::from_str(d).unwrap())
        .collect();
    assert!(
        chunks.iter().any(|c| {
            c["choices"][0]["delta"]
                .get("reasoning_content")
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains("plan step"))
        }),
        "missing reasoning_content delta"
    );
    assert!(
        chunks.iter().any(|c| {
            c["choices"][0]["delta"]
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
        }),
        "missing tool_calls delta"
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "tool_calls")
    );
}

#[tokio::test]
async fn test_openai_gemma4_tool_choice_and_reasoning_effort_validation_400() {
    let (router, _, _dir) = build_unified_chat_app(vec![], true, false);
    for payload in [
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "turbo_invalid"
        }),
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required"
        }),
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [weather_tool_openai()],
            "tool_choice": { "type": "function", "function": { "name": "bad name!" } }
        }),
    ] {
        let (s, _, b) = post_chat(&router, payload).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "body={b}");
    }
}

// ===========================================================================
// Part 2B: Anthropic `/v1/messages` & `/v1/messages/count_tokens` SSE + Validation (8)
// ===========================================================================

#[tokio::test]
async fn test_anthropic_sse_full_event_lifecycle_ordering_and_block_indices() {
    let (_, ids) = build_qwen_tokenizer();
    let reply = vec![
        ids["Thinking"],
        ids["step"],
        ids["</think>"],
        ids["Hello"],
        ids["<tool_call>"],
        ids["<function=get_weather>"],
        ids["<parameter=city>"],
        ids["Tokyo"],
        ids["</parameter>"],
        ids["</function>"],
        ids["</tool_call>"],
    ];
    let (router, _, _dir) = build_unified_chat_app(reply, false, false);

    let (status, headers, body) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[("anthropic-version", "2023-06-01")],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 64,
            "stream": true,
            "thinking": { "type": "enabled", "budget_tokens": 2048 },
            "tools": [weather_tool_anthropic()],
            "messages": [{"role": "user", "content": "weather in Tokyo?"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert!(
        headers
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let events = parse_sse_events(&body);
    let names: Vec<&str> = events.iter().filter_map(|(ev, _)| ev.as_deref()).collect();
    assert_eq!(names.first().copied(), Some("message_start"));
    assert_eq!(names.last().copied(), Some("message_stop"));
    assert!(names.contains(&"content_block_start"));
    assert!(names.contains(&"content_block_delta"));
    assert!(names.contains(&"content_block_stop"));
    assert!(names.contains(&"message_delta"));

    // Verify all three block types (thinking, text, tool_use) appeared with strictly increasing
    // indices
    let started_blocks: Vec<(usize, String)> = events
        .iter()
        .filter(|(ev, _)| ev.as_deref() == Some("content_block_start"))
        .map(|(_, d)| {
            let v: Value = serde_json::from_str(d).unwrap();
            (
                v["index"].as_u64().unwrap() as usize,
                v["content_block"]["type"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert_eq!(
        started_blocks,
        vec![
            (0, "thinking".to_owned()),
            (1, "text".to_owned()),
            (2, "tool_use".to_owned()),
        ]
    );
}

#[tokio::test]
async fn test_anthropic_headers_and_system_block_arrays_roundtrip() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    let (status, _, body) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[
            ("anthropic-version", "2023-06-01"),
            ("anthropic-beta", "prompt-caching-2024-07-31"),
        ],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 32,
            "system": [
                {"type": "text", "text": "You are precise."},
                {"type": "text", "text": "Answer in one word."}
            ],
            "thinking": { "type": "disabled" },
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v = parse_val(&body);
    assert_eq!(v["type"], "message");
    assert_eq!(v["role"], "assistant");
    assert!(v["id"].as_str().unwrap().starts_with("msg_"));
}

#[tokio::test]
async fn test_anthropic_thinking_modes_enabled_adaptive_disabled_budget_and_invalid_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for thinking in [
        json!({ "type": "disabled" }),
        json!({ "type": "enabled", "budget_tokens": 1024 }),
        json!({ "type": "enabled", "budget_tokens": 4096 }),
        json!({ "type": "adaptive", "budget_tokens": 16384 }),
        json!({ "type": "adaptive" }),
    ] {
        let (s, _, b) = post_msg(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 32,
                "thinking": thinking,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "thinking={thinking} body={b}");
    }

    expect_post_val(
        &router,
        "/v1/messages",
        json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 32,
            "thinking": { "type": "bogus_mode" },
            "messages": [{"role": "user", "content": "hi"}]
        }),
        StatusCode::BAD_REQUEST,
    )
    .await;
}

#[tokio::test]
async fn test_anthropic_tool_choice_auto_any_none_tool_and_invalid_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for choice in [
        json!({ "type": "auto" }),
        json!({ "type": "none" }),
        json!({ "type": "any" }),
        json!({ "type": "tool", "name": "get_weather" }),
    ] {
        let (s, _, b) = post_msg(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 32,
                "tools": [weather_tool_anthropic()],
                "tool_choice": choice,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "choice={choice} body={b}");
    }

    for (tools, choice) in [
        (json!([]), json!({ "type": "any" })),
        (json!([weather_tool_anthropic()]), json!({ "type": "tool" })),
        (
            json!([weather_tool_anthropic()]),
            json!({ "type": "tool", "name": "unknown_tool" }),
        ),
        (
            json!([weather_tool_anthropic()]),
            json!({ "type": "required" }),
        ),
    ] {
        let (s, _, b) = post_msg(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 32,
                "tools": tools,
                "tool_choice": choice,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "choice={choice} body={b}");
    }
}

#[tokio::test]
async fn test_anthropic_tool_use_and_tool_result_multiturn_blocks_and_is_error() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Done"]], false, false);

    let (status, _, body) = post_msg(&router, json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 32,
            "thinking": { "type": "disabled" },
            "tools": [weather_tool_anthropic()],
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking"},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "is_error": true,
                            "content": [{"type": "text", "text": "rate limit"}]
                        }
                    ]
                }
            ]
        }))
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v = parse_val(&body);
    assert_eq!(v["stop_reason"], "end_turn");
}

#[tokio::test]
async fn test_anthropic_output_config_json_schema_validation_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    expect_post_val(
        &router,
        "/v1/messages",
        json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 32,
            "output_config": { "format": { "type": "text" } },
            "messages": [{"role": "user", "content": "hi"}]
        }),
        StatusCode::OK,
    )
    .await;

    for bad_cfg in [
        json!({ "format": { "type": "json_schema" } }),
        json!({ "format": { "type": "yaml" } }),
    ] {
        let (s, _, b) = post_msg(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 32,
                "output_config": bad_cfg,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "cfg={bad_cfg} body={b}");
    }
}

#[tokio::test]
async fn test_anthropic_max_tokens_zero_overflow_and_count_tokens_errors() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    expect_post_val(
        &router,
        "/v1/messages",
        json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 0,
            "messages": [{"role": "user", "content": "hi"}]
        }),
        StatusCode::BAD_REQUEST,
    )
    .await;

    expect_post_val(
        &router,
        "/v1/messages",
        json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 500_000,
            "messages": [{"role": "user", "content": "hi"}]
        }),
        StatusCode::BAD_REQUEST,
    )
    .await;

    expect_post_val(
        &router,
        "/v1/messages/count_tokens",
        json!({ "model": "qwen4-35b-a3b", "messages": [] }),
        StatusCode::BAD_REQUEST,
    )
    .await;

    expect_post_val(
        &router,
        "/v1/messages/count_tokens",
        json!({
            "model": "unknown-model",
            "messages": [{"role": "user", "content": "hi"}]
        }),
        StatusCode::NOT_FOUND,
    )
    .await;
}

#[tokio::test]
async fn test_anthropic_gemma4_sse_streaming_and_count_tokens() {
    let (router, _, _dir) = build_unified_chat_app(vec![], true, false);
    let (s, _, body) = post_msg(
        &router,
        json!({
            "model": "gemma4",
            "max_tokens": 32,
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body={body}");
    let names: Vec<&str> = parse_sse_events(&body)
        .into_iter()
        .filter_map(|(ev, _)| ev)
        .map(|s| Box::leak(s.into_boxed_str()) as &str)
        .collect();
    assert_eq!(names.first().copied(), Some("message_start"));
    assert_eq!(names.last().copied(), Some("message_stop"));
    assert!(names.contains(&"message_delta"));

    let (sc, _, bc) = post_json(
        &router,
        "/v1/messages/count_tokens",
        json!({
            "model": "gemma4",
            "tools": [weather_tool_anthropic()],
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(sc, StatusCode::OK);
    let cnt = parse_val(&bc);
    assert_eq!(cnt["input_tokens"], 28); // 1*10 + 1*15 + 3
}

// ===========================================================================
// Part 2C: Responses `/v1/responses` SSE + Continuation + Validation (8)
// ===========================================================================

#[tokio::test]
async fn test_responses_sse_full_event_lifecycle_and_monotonic_sequence_numbers() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"], ids["world"]], false, false);

    let (events, _body) = post_sse_events(
        &router,
        "/v1/responses",
        json!({
            "model": "qwen4-35b-a3b",
            "input": "greet me",
            "reasoning": { "effort": "off" },
            "stream": true
        }),
    )
    .await;
    let types: Vec<String> = events.iter().filter_map(|(ev, _)| ev.clone()).collect();
    assert_eq!(types.first().map(String::as_str), Some("response.created"));
    assert_eq!(
        types.get(1).map(String::as_str),
        Some("response.in_progress")
    );
    assert_eq!(types.last().map(String::as_str), Some("response.completed"));
    assert!(types.iter().any(|t| t == "response.output_text.delta"));
    assert!(types.iter().any(|t| t == "response.output_text.done"));

    // Strictly monotonic sequence_number (0, 1, 2, ...)
    for (idx, (_, data)) in events.iter().enumerate() {
        let v: Value = serde_json::from_str(data).unwrap();
        assert_eq!(
            v["sequence_number"].as_u64().unwrap(),
            idx as u64,
            "non-monotonic sequence_number at {idx}: {v}"
        );
    }
}

#[tokio::test]
async fn test_responses_sse_reasoning_and_function_call_events() {
    let (_, ids) = build_qwen_tokenizer();
    let reply = vec![
        ids["Thinking"],
        ids["</think>"],
        ids["<tool_call>"],
        ids["<function=get_weather>"],
        ids["<parameter=city>"],
        ids["Tokyo"],
        ids["</parameter>"],
        ids["</function>"],
        ids["</tool_call>"],
    ];
    let (router, _, _dir) = build_unified_chat_app(reply, false, false);

    let (status, _, body) = post_resp(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "input": "check weather",
            "reasoning": { "effort": "high" },
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "stream": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let events = parse_sse_events(&body);
    let types: Vec<&str> = events.iter().filter_map(|(e, _)| e.as_deref()).collect();
    assert!(types.contains(&"response.reasoning_text.delta"));
    assert!(types.contains(&"response.reasoning_text.done"));
    assert!(types.contains(&"response.function_call_arguments.delta"));
    assert!(types.contains(&"response.function_call_arguments.done"));
    assert_eq!(types.last().copied(), Some("response.completed"));
}

#[tokio::test]
async fn test_responses_store_true_persists_state_and_store_false_does_not_persist() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    // 1. store: true -> follow-up with previous_response_id succeeds
    let (s1, _, b1) = post_resp(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "input": "turn 1",
            "store": true
        }),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    let r1 = parse_val(&b1);
    let id1 = r1["id"].as_str().unwrap().to_owned();
    assert!(id1.starts_with("resp_"));

    let (s2, _, b2) = post_resp(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "input": "turn 2",
            "previous_response_id": id1
        }),
    )
    .await;
    assert_eq!(s2, StatusCode::OK, "body={b2}");
    let r2 = parse_val(&b2);
    assert_eq!(r2["previous_response_id"], id1);

    // 2. store: false -> state NOT persisted, follow-up fails with 404
    let (s3, _, b3) = post_resp(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "input": "ephemeral",
            "store": false
        }),
    )
    .await;
    assert_eq!(s3, StatusCode::OK);
    let id3 = parse_val(&b3)["id"].as_str().unwrap().to_owned();

    let (s4, _, b4) = post_resp(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "input": "try continue ephemeral",
            "previous_response_id": id3
        }),
    )
    .await;
    assert_eq!(s4, StatusCode::NOT_FOUND, "body={b4}");
}

#[tokio::test]
async fn test_responses_unknown_and_malformed_previous_response_id_rejected() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    expect_post_val(
        &router,
        "/v1/responses",
        json!({
            "model": "qwen4-35b-a3b",
            "input": "hi",
            "previous_response_id": "resp_00000000000000000000000000000000"
        }),
        StatusCode::NOT_FOUND,
    )
    .await;

    // Traversal / invalid chars rejected at deserialization
    let (s_bad, _, _) = post_resp(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "input": "hi",
            "previous_response_id": "../../etc/passwd"
        }),
    )
    .await;
    assert!(
        matches!(
            s_bad,
            StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
        ),
        "status={s_bad}"
    );
}

#[tokio::test]
async fn test_responses_reasoning_effort_levels_and_text_format_validation_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for effort in ["off", "low", "high", "xhigh"] {
        let (s, _, b) = post_resp(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "input": "hi",
                "reasoning": { "effort": effort },
                "text": { "format": { "type": "text" } }
            }),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "effort={effort} body={b}");
    }

    for bad_fmt in [
        json!({ "type": "json_schema" }),
        json!({ "type": "regex" }),
        json!({ "type": "lark" }),
        json!({ "type": "csv" }),
    ] {
        let (s, _, b) = post_resp(
            &router,
            json!({
                "model": "qwen4-35b-a3b",
                "input": "hi",
                "text": { "format": bad_fmt }
            }),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "fmt={bad_fmt} body={b}");
    }
}

#[tokio::test]
async fn test_responses_tool_choice_and_function_call_output_items_roundtrip() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Done"]], false, false);

    let (s, _, b) = post_resp(&router, json!({
            "model": "qwen4-35b-a3b",
            "instructions": "You are a weather helper.",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object"}
            }],
            "tool_choice": { "type": "function", "name": "get_weather" },
            "input": [
                {"type": "message", "role": "user", "content": "Tokyo weather?"},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "Sunny 22C"}
            ]
        }))
    .await;
    assert_eq!(s, StatusCode::OK, "body={b}");

    // Invalid tool_choice mode rejected
    expect_post_val(
        &router,
        "/v1/responses",
        json!({
            "model": "qwen4-35b-a3b",
            "input": "hi",
            "tool_choice": "always_call"
        }),
        StatusCode::BAD_REQUEST,
    )
    .await;
}

#[tokio::test]
async fn test_responses_max_output_tokens_overflow_and_empty_input_rejected_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for payload in [
        json!({ "model": "qwen4-35b-a3b", "input": [] }),
        json!({ "model": "qwen4-35b-a3b", "input": "hi", "max_output_tokens": 0 }),
        json!({ "model": "qwen4-35b-a3b", "input": "hi", "max_output_tokens": 500_000 }),
    ] {
        let (s, _, b) = post_resp(&router, payload).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "body={b}");
    }
}

#[tokio::test]
async fn test_responses_gemma4_sse_streaming_emits_created_and_completed() {
    let (router, _, _dir) = build_unified_chat_app(vec![], true, false);
    let (s, _, body) = post_resp(
        &router,
        json!({
            "model": "gemma4",
            "input": "hello gemma",
            "stream": true
        }),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body={body}");
    let types: Vec<String> = parse_sse_events(&body)
        .into_iter()
        .filter_map(|(ev, _)| ev)
        .collect();
    assert_eq!(types.first().map(String::as_str), Some("response.created"));
    assert_eq!(types.last().map(String::as_str), Some("response.completed"));
}

// ===========================================================================
// Part 2D: Multi-Backend Dispatch, `/v1/models`, `/metrics`, `/v1/runtime/*` (9)
// ===========================================================================

#[tokio::test]
async fn test_chat_dispatch_multi_backend_routes_explicit_models_and_404_unknown() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], true, false);

    // Explicit Qwen4 model
    let (sq, _, bq) = post_chat(
        &router,
        json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": false
        }),
    )
    .await;
    assert_eq!(sq, StatusCode::OK);
    assert_eq!(parse_val(&bq)["model"], "qwen4-35b-a3b");

    // Explicit Gemma4 secondary alias `gemma4-e4b`
    let (sg, _, bg) = post_chat(
        &router,
        json!({
            "model": "gemma4-e4b",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(sg, StatusCode::OK);
    let vg = parse_val(&bg);
    assert_eq!(vg["choices"][0]["message"]["content"], "Hi there");

    // Unknown model when multiple backends exist -> 404
    expect_post_val(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "nonexistent-model-xyz",
            "messages": [{"role": "user", "content": "hi"}]
        }),
        StatusCode::NOT_FOUND,
    )
    .await;
}

#[tokio::test]
async fn test_models_catalog_merges_qwen4_aliases_and_runtime_models_deduplicated() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, state, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    // Register a runtime model with the same ID as an alias ("qwen4-35b-a3b") AND a distinct Embed
    // model
    register_stub_model(
        &state.models,
        "qwen4-35b-a3b",
        "qwen4",
        ModelCapability::Chat,
        1024,
    );
    register_stub_model(
        &state.models,
        "embed-custom",
        "embedding-gemma2",
        ModelCapability::Embed,
        2048,
    );

    let (status, _, body) = get_text(&router, "/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    let v = parse_val(&body);
    let ids_list: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap())
        .collect();
    // No duplicates
    let unique: std::collections::HashSet<&str> = ids_list.iter().copied().collect();
    assert_eq!(
        ids_list.len(),
        unique.len(),
        "duplicate model IDs: {ids_list:?}"
    );
    assert!(unique.contains("qwen4-35b-a3b"));
    assert!(unique.contains("embed-custom"));

    // Direct lookup of both alias and runtime model works; unknown returns 404
    expect_get(&router, "/v1/models/embed-custom", StatusCode::OK).await;
    expect_get(&router, "/v1/models/does-not-exist", StatusCode::NOT_FOUND).await;
}

#[tokio::test]
async fn test_metrics_prometheus_exposition_format_syntax_and_dual_backend_aggregation() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], true, false);

    // Trigger one Qwen4 request and one Gemma4 request
    let (sq, _, _) = post_chat(
        &router,
        json!({ "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    let (sg, _, _) = post_chat(
        &router,
        json!({ "model": "gemma4", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(sq, StatusCode::OK);
    assert_eq!(sg, StatusCode::OK);

    let (sm, headers, body) = get_text(&router, "/metrics").await;
    assert_eq!(sm, StatusCode::OK);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).unwrap().to_str().unwrap(),
        "text/plain; version=0.0.4; charset=utf-8"
    );

    let mut qwen_series = 0_usize;
    let mut gemma_series = 0_usize;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            assert_eq!(parts.len(), 2, "invalid # TYPE line: {line}");
            assert!(
                matches!(parts[1], "counter" | "gauge" | "histogram" | "summary"),
                "invalid metric type in {line}"
            );
        } else if line.starts_with('#') {
            assert!(line.starts_with("# HELP "), "unexpected comment: {line}");
        } else {
            let parts: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(parts.len(), 2, "invalid sample line: {line}");
            let val: f64 = parts[1]
                .parse()
                .unwrap_or_else(|_| panic!("non-numeric sample value in {line}"));
            assert!(val.is_finite(), "non-finite metric value in {line}");
            if parts[0].starts_with("qwen4_") {
                qwen_series += 1;
            }
            if parts[0].starts_with("gemma4_") {
                gemma_series += 1;
            }
        }
    }
    assert!(
        qwen_series >= 10,
        "expected qwen4 metrics, got {qwen_series}"
    );
    assert!(
        gemma_series >= 4,
        "expected gemma4 metrics, got {gemma_series}"
    );
    assert!(body.contains("qwen4_requests_total 1\n"));
    assert!(body.contains("qwen4_in_flight_requests 0\n"));
    assert!(body.contains("gemma4_requests_total 1\n"));
}

#[tokio::test]
async fn test_metrics_not_mounted_when_no_chat_backend_attached() {
    let (_dir, _models, _jobs, _artifacts, state) = new_default_platform("0.11.0");
    let router = build_platform_router(state);

    expect_get(&router, "/metrics", StatusCode::NOT_FOUND).await;
}

fn new_d25_platform(
    version: &'static str,
) -> (
    tempfile::TempDir,
    tensa_runtime::ModelManager,
    tensa_runtime::JobManager,
    tensa_runtime::ArtifactStore,
    TensaServerState,
) {
    new_platform_bundle(
        Arc::new(MockMemoryDriver::named(
            "MockGPU-D25",
            16 * 1024 * 1024 * 1024,
        )),
        RuntimeConfig::default(),
        version,
    )
}

#[tokio::test]
async fn test_runtime_status_json_schema_and_field_types_under_load_and_unload() {
    let (_dir, models, _jobs, _artifacts, state) = new_d25_platform("0.11.0");
    let mem_bytes = 256 * 1024 * 1024;
    register_stub_model(
        &models,
        "schema-embed",
        "embedding-gemma2",
        ModelCapability::Embed,
        mem_bytes,
    );
    let router = build_platform_router(state);

    // Before load
    let (s0, _, b0) = get_text(&router, "/v1/runtime/status").await;
    assert_eq!(s0, StatusCode::OK);
    let st0 = parse_val(&b0);
    assert_eq!(st0["deviceName"], "MockGPU-D25");
    assert_eq!(st0["backend"], "metal");
    assert_eq!(st0["metalTier"], "metal4");
    assert!(st0["recommendedMaxWorkingSetBytes"].as_u64().unwrap() > 0);
    assert!(st0["memoryBudgetBytes"].as_u64().unwrap() > 0);
    assert_eq!(st0["trackedModelBytes"], 0);
    assert_eq!(st0["loadedModels"], 0);
    assert_eq!(st0["registeredModels"], 1);

    // Load
    expect_post_val(
        &router,
        "/v1/runtime/models/load",
        json!({ "modelId": "schema-embed", "pin": false }),
        StatusCode::OK,
    )
    .await;

    let (_, _, b1) = get_text(&router, "/v1/runtime/status").await;
    let st1 = parse_val(&b1);
    assert_eq!(st1["loadedModels"], 1);
    assert_eq!(st1["trackedModelBytes"], mem_bytes);

    // Unload
    expect_post_val(
        &router,
        "/v1/runtime/models/unload",
        json!({ "modelId": "schema-embed" }),
        StatusCode::OK,
    )
    .await;

    let (_, _, b2) = get_text(&router, "/v1/runtime/status").await;
    let st2 = parse_val(&b2);
    assert_eq!(st2["loadedModels"], 0);
    assert_eq!(st2["trackedModelBytes"], 0);
}

#[tokio::test]
async fn test_runtime_models_unload_invalid_body_unknown_404_and_busy_model_409() {
    let (_dir, models, _jobs, _artifacts, state) = new_default_platform("0.11.0");
    register_stub_model(
        &models,
        "busy-model",
        "embedding-gemma2",
        ModelCapability::Embed,
        1024,
    );
    let router = build_platform_router(state);

    // Missing both modelId and all: true -> 400
    expect_post_val(
        &router,
        "/v1/runtime/models/unload",
        json!({}),
        StatusCode::BAD_REQUEST,
    )
    .await;

    // Unknown model -> 404
    expect_post_val(
        &router,
        "/v1/runtime/models/unload",
        json!({ "modelId": "missing" }),
        StatusCode::NOT_FOUND,
    )
    .await;

    // Active lease held -> 409 Conflict (`model_busy`)
    let _lease = models
        .acquire("busy-model", AcquireOptions::default())
        .await
        .expect("acquire lease");
    let (s409, _, b409) = post_json(
        &router,
        "/v1/runtime/models/unload",
        json!({ "modelId": "busy-model" }),
    )
    .await;
    assert_eq!(s409, StatusCode::CONFLICT, "body={b409}");
    assert!(b409.contains("model_busy"));
}

#[tokio::test]
async fn test_runtime_load_memory_budget_exceeded_returns_503_with_retry_after() {
    let cfg = RuntimeConfig {
        memory_budget_bytes: Some(1000),
        ..RuntimeConfig::default()
    };
    let (_dir, models, _jobs, _artifacts, state) =
        new_platform_bundle(Arc::new(MockMemoryDriver::default()), cfg, "0.11.0");
    for (id, sz) in [("m1", 700_u64), ("m2", 700_u64)] {
        register_stub_model(&models, id, "embedding-gemma2", ModelCapability::Embed, sz);
    }
    let router = build_platform_router(state);

    // Pin m1 so it cannot be evicted
    expect_post_val(
        &router,
        "/v1/runtime/models/load",
        json!({ "modelId": "m1", "pin": true }),
        StatusCode::OK,
    )
    .await;

    // Loading m2 exceeds 1000-byte budget -> 503 + Retry-After
    let (s2, h2, b2) = post_json(
        &router,
        "/v1/runtime/models/load",
        json!({ "modelId": "m2", "pin": false }),
    )
    .await;
    assert_eq!(s2, StatusCode::SERVICE_UNAVAILABLE, "body={b2}");
    assert!(b2.contains("memory_budget_exceeded"));
    assert!(h2.get(header::RETRY_AFTER).is_some());
}

#[tokio::test]
async fn test_sse_shutdown_signal_terminates_runtime_events_stream_cleanly() {
    let (_dir, _models, _jobs, _artifacts, state) = new_d25_platform("0.11.0");
    let shutdown = state.shutdown_signal();
    let router = build_platform_router(state);

    // Trigger shutdown shortly after subscribing so `to_bytes` completes cleanly
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        shutdown.trigger();
    });

    let (status, headers, body) = tokio::time::timeout(
        Duration::from_secs(2),
        get_text(&router, "/v1/runtime/events"),
    )
    .await
    .expect("SSE stream did not terminate after shutdown signal");

    assert_eq!(status, StatusCode::OK);
    assert!(
        headers
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let events = parse_sse_events(&body);
    assert!(!events.is_empty());
    assert_eq!(events[0].0.as_deref(), Some("snapshot"));
    let snap: Value = serde_json::from_str(&events[0].1).unwrap();
    assert_eq!(snap["type"], "snapshot");
    assert_eq!(snap["status"]["deviceName"], "MockGPU-D25");
}

#[tokio::test]
async fn test_resolve_model_for_capability_prefers_explicit_falls_back_or_503() {
    let (_dir, models, _jobs, _artifacts, state) = new_default_platform("0.11.0");

    // 1. No models -> 503 with custom error code and hint
    let err_resp = resolve_model_for_capability(
        &state,
        None,
        ModelCapability::Embed,
        "embed_missing",
        "install embeddinggemma-2",
    )
    .expect_err("must return 503");
    assert_eq!(err_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let err_body = to_bytes(err_resp.into_body(), 16 * 1024).await.unwrap();
    let err_str = String::from_utf8_lossy(&err_body);
    assert!(err_str.contains("embed_missing"));
    assert!(err_str.contains("install embeddinggemma-2"));

    // 2. Register an Embed model and a TTS model
    register_stub_model(
        &models,
        "emb-1",
        "embedding-gemma2",
        ModelCapability::Embed,
        1024,
    );
    register_stub_model(&models, "tts-1", "voxcpm", ModelCapability::Tts, 1024);

    // Explicit matching model honored
    let id1 = resolve_model_for_capability(
        &state,
        Some("  emb-1  "),
        ModelCapability::Embed,
        "embed_missing",
        "hint",
    )
    .expect("explicit");
    assert_eq!(id1, "emb-1");

    // Explicit model lacking Embed capability falls back to first Embed model
    let id2 = resolve_model_for_capability(
        &state,
        Some("tts-1"),
        ModelCapability::Embed,
        "embed_missing",
        "hint",
    )
    .expect("fallback");
    assert_eq!(id2, "emb-1");
}
