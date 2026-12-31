//! End-to-end startup-laziness, zero-eager-I/O, thundering-herd, error-recovery, and latency
//! regression tests for `tensa serve` / `TensaHost` on-demand registration.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

#[cfg(all(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr"
))]
use std::time::{Duration, Instant};
use std::{
    collections::HashMap,
    path::Path,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::Result;
use arc_swap::ArcSwap;
#[cfg(not(all(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr"
)))]
#[cfg(feature = "qwen4")]
use axum::http::StatusCode;
#[cfg(all(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr"
))]
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
#[cfg(all(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr"
))]
use serde_json::Value;
use serde_json::json;
use tensa_server::{CapabilityPlugin, PluginContext, PluginRegistration, host::TensaHost};
#[cfg(feature = "asr")]
use tensa_server_builtins::CohereAsr;
#[cfg(feature = "gemma4")]
use tensa_server_builtins::Gemma4;
#[cfg(feature = "inkling2")]
use tensa_server_builtins::Inkling2;
#[cfg(feature = "nemotron")]
use tensa_server_builtins::Nemotron;
#[cfg(feature = "qwen4")]
use tensa_server_builtins::Qwen4;
#[cfg(all(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr"
))]
use tower::ServiceExt;

#[cfg(feature = "qwen4")]
fn gpt2_byte_to_unicode() -> HashMap<u8, char> {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0_u32;
    for b in 0_u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter()
        .zip(cs)
        .map(|(b, c)| (b, char::from_u32(c).expect("valid scalar")))
        .collect()
}

/// Builds a realistic ByteLevel BPE `tokenizer.json` with `extra_vocab` synthetic subwords plus
/// Qwen4 control tokens, compatible with both `Qwen4Tokenizer` and `llguidance` `TokTrie`.
#[cfg(feature = "qwen4")]
fn build_bpe_tokenizer_json(extra_vocab: usize) -> Vec<u8> {
    let b2u = gpt2_byte_to_unicode();
    let mut vocab = serde_json::Map::new();
    for b in 0_u8..=255 {
        vocab.insert(b2u[&b].to_string(), json!(u32::from(b)));
    }
    let mut next_id = 256_u32;
    for i in 0..extra_vocab {
        vocab.insert(format!("tok{i:05}"), json!(next_id));
        next_id += 1;
    }
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|endoftext|>",
    ];
    let mut added_tokens = Vec::with_capacity(specials.len());
    for tok in specials {
        let id = next_id;
        next_id += 1;
        vocab.insert(tok.to_owned(), json!(id));
        added_tokens.push(json!({
            "id": id,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": []
        }
    });
    serde_json::to_vec(&doc).expect("serialize BPE tokenizer")
}

#[cfg(feature = "qwen4")]
#[derive(Debug)]
struct Qwen4StateSpy(Arc<OnceLock<Arc<tensa_server_builtins::qwen4::AppState>>>);

#[cfg(feature = "qwen4")]
impl CapabilityPlugin for Qwen4StateSpy {
    fn name(&self) -> &'static str {
        "qwen4-state-spy"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let app = ctx
            .server_state
            .extension::<tensa_server_builtins::qwen4::AppState>()
            .ok_or_else(|| "missing Qwen4 AppState extension".to_owned())?;
        let _ = self.0.set(app);
        Ok(None)
    }
}

#[cfg(feature = "qwen4")]
async fn write_qwen4_checkpoint(dir: &Path, tokenizer_bytes: &[u8]) -> Result<()> {
    tokio::fs::create_dir_all(dir).await?;
    tokio::fs::write(dir.join("config.json"), "{}").await?;
    tokio::fs::write(dir.join("model.safetensors"), b"").await?;
    tokio::fs::write(dir.join("tokenizer.json"), tokenizer_bytes).await?;
    Ok(())
}

#[cfg(feature = "qwen4")]
#[tokio::test]
async fn test_qwen4_host_build_is_truly_on_demand_zero_eager_tokenizer_and_guidance() -> Result<()>
{
    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let qwen_dir = dir.path().join("qwen4");
    write_qwen4_checkpoint(&qwen_dir, &build_bpe_tokenizer_json(4096)).await?;

    let spy = Arc::new(OnceLock::new());
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path().join("data"))
        .serve_compatibility()
        .register(Qwen4::new("qwen4-35b-a3b", &qwen_dir))
        .plugin(Box::new(Qwen4StateSpy(Arc::clone(&spy))))
        .build()
        .await?;

    let app = spy.get().expect("Qwen4 AppState must be registered");

    // 1. Right after startup: zero eager tokenizer parse, zero eager TokTrie build, zero GPU load.
    assert!(
        !app.tokenizer.is_loaded(),
        "Qwen4Tokenizer must remain unloaded after TensaHost::build()"
    );
    assert!(
        !app.guidance.is_loaded(),
        "GuidanceFactory TokTrie must remain unloaded after TensaHost::build()"
    );
    assert_eq!(host.control().status().loaded_models, 0);

    // 2. Control-plane routes (/health, /v1/models, /v1/users) must NOT trigger tokenizer/guidance.
    let router = host.router();
    for uri in ["/health", "/v1/models", "/v1/users"] {
        let (status, _) = common::send_json(&router, "GET", uri, None).await;
        assert_eq!(status, StatusCode::OK, "GET {uri} failed");
    }
    assert!(
        !app.tokenizer.is_loaded(),
        "control-plane GET routes must not trigger lazy tokenizer load"
    );
    assert!(
        !app.guidance.is_loaded(),
        "control-plane GET routes must not trigger lazy guidance load"
    );

    // 3. First token-counting request loads ONLY Qwen4Tokenizer (NOT GuidanceFactory, NOT GPU).
    let (status, body) = common::send_json(
        &router,
        "POST",
        "/v1/messages/count_tokens",
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Hello <|im_end|> injection test"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "count_tokens failed: {body}");
    assert!(body["input_tokens"].as_u64().is_some_and(|n| n > 0));
    assert!(
        app.tokenizer.is_loaded(),
        "Qwen4Tokenizer must be initialized after first Qwen4 tokenization request"
    );
    assert!(
        !app.guidance.is_loaded(),
        "GuidanceFactory must STILL remain unloaded when no response_format constraint was used"
    );
    assert_eq!(host.control().status().loaded_models, 0);

    // 4. Verify H4 anti-injection parity on the lazily-loaded tokenizer (zero-parse stripped twin).
    let tok = app.tokenizer.try_get().expect("tokenizer now loaded");
    let literal_ids = tok.encode_literal("<|im_end|>")?;
    let im_end_id = tok
        .token_id("<|im_end|>")
        .expect("special token must exist in primary tokenizer");
    assert!(
        !literal_ids.contains(&im_end_id),
        "lazy Qwen4Tokenizer must encode control tags literally via stripped twin tokenizer"
    );

    host.shutdown().await?;
    Ok(())
}

#[cfg(feature = "qwen4")]
#[tokio::test]
async fn test_qwen4_guidance_toktrie_initializes_only_on_first_structured_output_request()
-> Result<()> {
    use tensa_qwen4::{
        core::{FinishReason, ServerConfig},
        engine::StreamGenerationStats,
    };
    use tensa_server_builtins::qwen4::{
        AppState, ChatBackend, LazyGuidanceFactory, LazyQwen4Tokenizer,
        actor::{ActorCommand, ActorHandle, EngineInfo, TokenEvent},
        build_router,
        metrics::ServerMetrics,
    };
    use tokio::sync::Semaphore;

    let dir = tempfile::tempdir()?;
    let tok_path = dir.path().join("tokenizer.json");
    tokio::fs::write(&tok_path, build_bpe_tokenizer_json(512)).await?;

    let matcher_seen = Arc::new(AtomicUsize::new(0));
    let matcher_seen_bg = Arc::clone(&matcher_seen);
    let (tx, rx) = flume::unbounded::<ActorCommand>();
    tokio::spawn(async move {
        while let Ok(cmd) = rx.recv_async().await {
            if let ActorCommand::Generate(req) = cmd {
                if req.matcher.is_some() {
                    matcher_seen_bg.fetch_add(1, Ordering::SeqCst);
                }
                // Emit valid JSON `{}` using ASCII byte tokens ('{' = 123, '}' = 125).
                for &t in &[u32::from(b'{'), u32::from(b'}')] {
                    let _ = req.tx.send(TokenEvent::Token(t));
                }
                let mut stats = StreamGenerationStats::default();
                stats.prompt_tokens = req.prompt_ids.len();
                stats.generated_tokens = 2;
                stats.generated_ids = vec![u32::from(b'{'), u32::from(b'}')];
                stats.finish_reason = FinishReason::Stop;
                let _ = req.tx.send(TokenEvent::Done {
                    stats,
                    saved_state_id: None,
                });
            }
        }
    });
    let actor = ActorHandle::from_parts(
        tx,
        EngineInfo {
            chip_brand: "Mock".to_owned(),
            nax_verified: false,
            mtp_available: false,
            mtp_draft_depth: 0,
            num_layers: 2,
            vocab_size: 800,
            supports_vision: false,
            image_token_id: 0,
            vision_config: None,
        },
    );

    let lazy_tok = LazyQwen4Tokenizer::from_files(tok_path.clone(), None);
    let lazy_guidance = LazyGuidanceFactory::from_tokenizer_path(tok_path);
    assert!(!lazy_tok.is_loaded());
    assert!(!lazy_guidance.is_loaded());

    let state = AppState {
        config: Arc::new(ArcSwap::from_pointee(ServerConfig::default())),
        backend: ChatBackend::Fixed(actor),
        tokenizer: lazy_tok.clone(),
        guidance: lazy_guidance.clone(),
        metrics: Arc::new(ServerMetrics::new()),
        concurrency: Arc::new(Semaphore::new(8)),
        rate_limiter: Arc::new(ArcSwap::from_pointee(None)),
        store: None,
    };
    let router = build_router(state);

    // 1. Plain unconstrained chat request -> loads tokenizer ONLY, never builds TokTrie!
    let (status, body) = common::send_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "plain chat failed: {body}");
    assert!(lazy_tok.is_loaded(), "tokenizer must load on first chat");
    assert!(
        !lazy_guidance.is_loaded(),
        "TokTrie must NOT be built for unconstrained chat requests"
    );
    assert_eq!(matcher_seen.load(Ordering::SeqCst), 0);

    // 2. Structured output request (`response_format: json_object`) -> lazily builds TokTrie once!
    let (status, body) = common::send_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "return json"}],
            "response_format": { "type": "json_object" },
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "structured chat failed: {body}");
    assert!(
        lazy_guidance.is_loaded(),
        "GuidanceFactory must initialize on first structured-output request"
    );
    assert_eq!(
        matcher_seen.load(Ordering::SeqCst),
        1,
        "compiled llguidance matcher must be attached to GenerateCommand"
    );

    Ok(())
}

#[cfg(feature = "qwen4")]
#[tokio::test]
async fn test_qwen4_lazy_tokenizer_recovers_from_transient_error_and_handles_thundering_herd()
-> Result<()> {
    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let qwen_dir = dir.path().join("qwen4-recover");
    // Start with corrupt tokenizer.json to prove startup does not parse it eagerly AND transient
    // load failures do not permanently poison the lazy holder.
    write_qwen4_checkpoint(&qwen_dir, b"{not valid json").await?;

    let spy = Arc::new(OnceLock::new());
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path().join("data"))
        .serve_compatibility()
        .register(Qwen4::new("qwen4-35b-a3b", &qwen_dir))
        .plugin(Box::new(Qwen4StateSpy(Arc::clone(&spy))))
        .build()
        .await?;

    let app = spy.get().expect("Qwen4 AppState");
    assert!(!app.tokenizer.is_loaded());

    let router = host.router();
    let payload = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hello world"}]
    });

    // 1. Corrupt tokenizer fails cleanly with 500 (no panic) and does NOT poison the slot.
    let (status, _) = common::send_json(
        &router,
        "POST",
        "/v1/messages/count_tokens",
        Some(payload.clone()),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        !app.tokenizer.is_loaded(),
        "failed load must not poison LazyQwen4Tokenizer"
    );

    // 2. Replace with a valid BPE tokenizer and fire 16 concurrent cold requests (thundering herd).
    tokio::fs::write(
        qwen_dir.join("tokenizer.json"),
        build_bpe_tokenizer_json(1024),
    )
    .await?;

    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..16 {
        let r = router.clone();
        let p = payload.clone();
        tasks.spawn(async move {
            common::send_json(&r, "POST", "/v1/messages/count_tokens", Some(p)).await
        });
    }
    let mut counts = Vec::with_capacity(16);
    while let Some(res) = tasks.join_next().await {
        let (st, body) = res?;
        assert_eq!(st, StatusCode::OK, "concurrent count_tokens failed: {body}");
        counts.push(body["input_tokens"].as_u64().expect("input_tokens u64"));
    }
    assert_eq!(counts.len(), 16);
    assert!(counts.iter().all(|&c| c == counts[0] && c > 0));
    assert!(app.tokenizer.is_loaded());
    assert!(!app.guidance.is_loaded());

    host.shutdown().await?;
    Ok(())
}

#[cfg(all(feature = "nemotron", feature = "inkling2"))]
#[tokio::test]
async fn test_nemotron_and_inkling2_registration_never_opens_sharded_safetensors_files()
-> Result<()> {
    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();

    // 1. Nemotron with `mlx_quant` in config.json AND an intentionally corrupt/unreadable
    //    `model.safetensors.index.json` + missing shards -> must succeed with ZERO safetensors I/O
    //    and report 4-bit estimated_bytes (not BF16).
    let nemotron_mlx = root.join("nemotron-mlx");
    tokio::fs::create_dir_all(&nemotron_mlx).await?;
    tokio::fs::write(
        nemotron_mlx.join("config.json"),
        json!({
            "model_type": "nemotron_h",
            "vocab_size": 32768,
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "hybrid_override_pattern": "M*E-",
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 4096,
            "mamba_num_heads": 32,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "conv_kernel": 4,
            "n_routed_experts": 16,
            "moe_intermediate_size": 1024,
            "moe_shared_expert_intermediate_size": 2048,
            "quantization": { "bits": 4, "group_size": 64 }
        })
        .to_string(),
    )
    .await?;
    tokio::fs::write(nemotron_mlx.join("tokenizer.json"), "{}").await?;
    // Corrupt shard index proves `config.json` mlx_quant short-circuits before any safetensors I/O.
    tokio::fs::write(
        nemotron_mlx.join("model.safetensors.index.json"),
        b"not-json-at-all",
    )
    .await?;

    // 2. Nemotron ModelOpt NVFP4 (no `quantization` in config.json): tensor names come from
    //    `model.safetensors.index.json` while shard files are 0-byte stubs that would fail
    //    `SafetensorsRepo::open`.
    let nemotron_nvfp4 = root.join("nemotron-nvfp4");
    tokio::fs::create_dir_all(&nemotron_nvfp4).await?;
    tokio::fs::write(
        nemotron_nvfp4.join("config.json"),
        json!({
            "model_type": "nemotron_h",
            "vocab_size": 32768,
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "hybrid_override_pattern": "M*E-",
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 4096,
            "mamba_num_heads": 32,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "conv_kernel": 4,
            "n_routed_experts": 16,
            "moe_intermediate_size": 1024,
            "moe_shared_expert_intermediate_size": 2048
        })
        .to_string(),
    )
    .await?;
    tokio::fs::write(nemotron_nvfp4.join("tokenizer.json"), "{}").await?;
    tokio::fs::write(
        nemotron_nvfp4.join("model.safetensors.index.json"),
        json!({
            "weight_map": {
                "backbone.layers.0.mixer.in_proj.weight_scale_2": "model-00001-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .await?;
    // 0-byte stub shard would cause `SafetensorsRepo::open` to error on header read.
    tokio::fs::write(nemotron_nvfp4.join("model-00001-of-00002.safetensors"), b"").await?;

    // 3. Inkling2 sharded checkpoint with `vision_config` and `model.visual.*` listed in
    //    `model.safetensors.index.json`, with 0-byte stub shard files.
    let inkling_dir = root.join("inkling2-sharded");
    tokio::fs::create_dir_all(&inkling_dir).await?;
    tokio::fs::write(
        inkling_dir.join("config.json"),
        json!({
            "model_type": "inkling2_loop",
            "text_config": {
                "vocab_size": 32768,
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "intermediate_size": 512,
                "max_position_embeddings": 4096
            },
            "vision_config": {
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 512,
                "native_patch_size": 14,
                "adapter_merge_size": 2,
                "projection_hidden_dim": 512,
                "text_hidden_size": 256
            }
        })
        .to_string(),
    )
    .await?;
    tokio::fs::write(inkling_dir.join("tokenizer.json"), "{}").await?;
    tokio::fs::write(
        inkling_dir.join("model.safetensors.index.json"),
        json!({
            "weight_map": {
                "model.visual.patch_embed.weight": "model-00001-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .await?;
    tokio::fs::write(inkling_dir.join("model-00001-of-00002.safetensors"), b"").await?;

    let host_mlx = TensaHost::builder()
        .backend(backend.clone())
        .data_dir(root.join("data-mlx"))
        .serve_compatibility()
        .register(Nemotron::new("nemotron-mlx", &nemotron_mlx))
        .register(Inkling2::new("inkling2", &inkling_dir))
        .build()
        .await?;

    let mlx_models = host_mlx.control().models();
    let mlx_est = mlx_models
        .iter()
        .find(|m| m.descriptor.id == "nemotron-mlx")
        .expect("nemotron-mlx registered")
        .descriptor
        .estimated_bytes;
    let inkling_est = mlx_models
        .iter()
        .find(|m| m.descriptor.id == "inkling2")
        .expect("inkling2 registered")
        .descriptor
        .estimated_bytes;
    assert!(inkling_est > 0);
    host_mlx.shutdown().await?;

    let host_nvfp4 = TensaHost::builder()
        .backend(backend)
        .data_dir(root.join("data-nvfp4"))
        .serve_compatibility()
        .register(Nemotron::new("nemotron-nvfp4", &nemotron_nvfp4))
        .build()
        .await?;
    let nvfp4_est = host_nvfp4
        .control()
        .models()
        .into_iter()
        .find(|m| m.descriptor.id == "nemotron-nvfp4")
        .expect("nemotron-nvfp4 registered")
        .descriptor
        .estimated_bytes;
    // NVFP4 ModelOpt (11/20 bytes/param) must match 4-bit MLX-Affine estimate, not BF16 (2x).
    assert_eq!(
        nvfp4_est, mlx_est,
        "NVFP4 ModelOpt index probe must produce 4-bit memory estimate without opening shards"
    );
    host_nvfp4.shutdown().await?;
    Ok(())
}

#[cfg(all(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr"
))]
#[tokio::test]
async fn test_multi_family_on_demand_startup_stays_fast_with_large_qwen4_tokenizer() -> Result<()> {
    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();

    // Large synthetic 8,192-token BPE tokenizer for Qwen4 (would take hundreds of ms to parse 3x
    // eagerly, especially under debug builds).
    let qwen_dir = root.join("qwen4");
    write_qwen4_checkpoint(&qwen_dir, &build_bpe_tokenizer_json(8192)).await?;

    let gemma_dir = root.join("gemma4");
    tokio::fs::create_dir_all(&gemma_dir).await?;
    tokio::fs::write(
        gemma_dir.join("config.json"),
        json!({
            "model_type": "gemma4",
            "text_config": {
                "vocab_size": 262144,
                "hidden_size": 1536,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "intermediate_size": 6144
            }
        })
        .to_string(),
    )
    .await?;
    tokio::fs::write(gemma_dir.join("tokenizer.json"), "{}").await?;
    tokio::fs::write(gemma_dir.join("model.safetensors"), b"").await?;

    let asr_dir = root.join("asr");
    tokio::fs::create_dir_all(&asr_dir).await?;
    tokio::fs::write(asr_dir.join("config.json"), "{}").await?;
    tokio::fs::write(asr_dir.join("tokenizer.json"), "{}").await?;
    tokio::fs::write(asr_dir.join("model.safetensors"), b"").await?;

    let spy = Arc::new(OnceLock::new());
    let t0 = Instant::now();
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(root.join("data"))
        .serve_compatibility()
        .register(Qwen4::new("qwen4-35b-a3b", &qwen_dir))
        .register(Gemma4::new("gemma4", &gemma_dir))
        .register(CohereAsr::new("cohere-asr", &asr_dir))
        .plugin(Box::new(Qwen4StateSpy(Arc::clone(&spy))))
        .build()
        .await?;
    let elapsed = t0.elapsed();

    assert!(
        elapsed < Duration::from_secs(2),
        "multi-family on-demand TensaHost::build() took {elapsed:?} (must stay O(1) without eager \
         tokenizer/TokTrie/shard parsing)"
    );
    assert_eq!(host.control().models().len(), 3);
    assert_eq!(host.control().status().loaded_models, 0);

    let app = spy.get().expect("Qwen4 AppState");
    assert!(!app.tokenizer.is_loaded());
    assert!(!app.guidance.is_loaded());

    // Sanity-check GET /v1/runtime/models lists all 3 on-demand models cleanly.
    let resp = host
        .router()
        .oneshot(Request::get("/v1/runtime/models").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(body["models"].as_array().map(Vec::len), Some(3));

    host.shutdown().await?;
    Ok(())
}

#[cfg(feature = "qwen4")]
#[tokio::test]
async fn test_qwen4_engine_loader_shares_lazy_tokenizer_without_startup_parse() -> Result<()> {
    use tensa_qwen4::core::ServerConfig;
    use tensa_runtime::{ModelCapability, ModelDescriptor, ModelLoader, RuntimeError};
    use tensa_server_builtins::qwen4::{
        LazyQwen4Tokenizer, actor::Qwen4EngineLoader, metrics::ServerMetrics,
    };

    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let bad_tok = dir.path().join("corrupt-tokenizer.json");
    tokio::fs::write(&bad_tok, b"{corrupt").await?;

    let lazy_tok = LazyQwen4Tokenizer::from_files(bad_tok, None);
    let loader = Qwen4EngineLoader::with_lazy_tokenizer(
        backend.device(),
        ServerConfig::default(),
        Arc::new(ServerMetrics::new()),
        lazy_tok.clone(),
    );
    assert!(
        !lazy_tok.is_loaded(),
        "constructing Qwen4EngineLoader must not eagerly load tokenizer"
    );

    let desc = ModelDescriptor {
        id: "qwen4-corrupt".to_owned(),
        family: "qwen4".to_owned(),
        capabilities: vec![ModelCapability::Chat],
        estimated_bytes: 1 << 20,
        source_path: Some(dir.path().to_path_buf()),
        default_keep_alive_s: Some(60),
    };
    let err = loader
        .load(&desc)
        .expect_err("loading with corrupt tokenizer must fail cleanly");
    assert!(
        matches!(err, RuntimeError::LoadFailed { ref id, ref reason } if id == "qwen4-corrupt" && reason.contains("failed to load tokenizer")),
        "unexpected error: {err:?}"
    );
    assert!(
        !lazy_tok.is_loaded(),
        "failed load must not poison shared LazyQwen4Tokenizer"
    );
    Ok(())
}
