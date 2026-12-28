//! Real-checkpoint smoke verification for `Nemotron-Labs-Cascade-3-30B-A3B` (`clade:RFC-160`,
//! `clade:PLAN-122` Phase 4).
//!
//! Run serially on a 64 GB Mac after pulling `cascade3-4bit`:
//! ```bash
//! cargo test --release -p nemotron-conformance --test phase4_real_checkpoint_smoke -- --ignored --test-threads=1 --nocapture
//! ```
#![cfg(any(target_os = "macos", target_os = "ios"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::print_stdout
)]

use std::{env, path::PathBuf, sync::Arc};

use tensa_core::Backend;
use tensa_metal::MetalContext;
use tensa_nemotron::{
    ChatMessage, ChatRole, FinishReason, GenerationOptions, NemotronChatModel,
    NemotronChatTemplate, NemotronConfig, NemotronKvPrecision, NemotronSessionId, SamplingParams,
    TemplateRenderOptions, ToolDefinition,
};

fn find_cascade3_dir() -> Option<PathBuf> {
    if let Ok(p) = env::var("NEMOTRON_MODEL_DIR") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
    }
    let home = env::var_os("HOME").map(PathBuf::from)?;
    let hub = home.join(".cache/huggingface/hub");
    for repo in [
        "models--mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
        "models--vroomfondel--Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-ModelOpt",
        "models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B",
    ] {
        let snaps = hub.join(repo).join("snapshots");
        if let Ok(rd) = std::fs::read_dir(&snaps) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.join("config.json").is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

#[test]
fn real_snapshot_config_and_template_parse_when_present() {
    let Some(dir) = find_cascade3_dir() else {
        return;
    };
    let cfg = NemotronConfig::from_checkpoint_dir(&dir).expect("parse real config.json");
    assert_eq!(cfg.num_hidden_layers, 52);
    assert_eq!(cfg.hidden_size, 2688);
    assert_eq!(cfg.vocab_size, 131_072);
    let sched = cfg.schedule();
    assert_eq!(sched.num_mamba, 23);
    assert_eq!(sched.num_moe, 23);
    assert_eq!(sched.num_attention, 6);

    let tpl = NemotronChatTemplate::load_from_dir(&dir).expect("load real chat_template.jinja");
    let msgs = vec![
        ChatMessage::text(ChatRole::System, "Be concise."),
        ChatMessage::text(ChatRole::User, "What is 2 + 2?"),
    ];
    let tools = vec![ToolDefinition {
        name: "get_weather".to_owned(),
        description: "Get weather for a city.".to_owned(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "description": "City name" }
            },
            "required": ["city"]
        }),
    }];
    let rendered = tpl
        .render(&msgs, &tools, TemplateRenderOptions::default())
        .expect("render real chat_template.jinja");
    assert!(rendered.contains("<tools>"), "missing <tools>: {rendered}");
    assert!(
        rendered.contains("<|im_start|>assistant\n<think>"),
        "missing assistant think header: {rendered}"
    );
}

#[test]
#[ignore = "loads 16.6 GiB Cascade-3-30B-A3B checkpoint; run serially with --test-threads=1"]
fn real_cascade3_end_to_end_reasoning_tools_prefix_cache_and_unload() {
    let dir = find_cascade3_dir().expect("Cascade-3 checkpoint not found locally");
    let dev = Arc::new(MetalContext::new().expect("MetalContext"));
    let alloc_before = dev.current_allocated_bytes();

    let mut chat =
        NemotronChatModel::load_from_dir(Arc::clone(&dev), &dir, 4096, NemotronKvPrecision::Bf16)
            .expect("load real Cascade-3");

    // 1. Deterministic greedy math reasoning check (17 * 23 = 391)
    let msgs = vec![
        ChatMessage::text(ChatRole::System, "You are a concise, accurate assistant."),
        ChatMessage::text(
            ChatRole::User,
            "What is 17 * 23? Reply with just the number.",
        ),
    ];
    let opts = GenerationOptions {
        max_tokens: 256,
        sampling: SamplingParams::greedy(),
        enable_thinking: true,
        ..GenerationOptions::default()
    };
    let sid = NemotronSessionId::new("real-math");
    let r = chat
        .generate_chat_stream_for_session(&sid, &msgs, &[], &opts, None, |_| {})
        .expect("generate math");
    println!(
        "Math result: reasoning={:?}, text={:?}, finish={:?}, ttft={:.1}ms, decode={:.2} tok/s",
        r.reasoning, r.text, r.finish_reason, r.ttft_ms, r.decode_tok_s
    );
    assert!(
        r.text.contains("391") || r.reasoning.contains("391"),
        "expected 391 in output: text={:?} reasoning={:?}",
        r.text,
        r.reasoning
    );
    assert!(matches!(
        r.finish_reason,
        FinishReason::Stop | FinishReason::Length
    ));

    // 2. Prefix cache hit on follow-up turn
    let msgs2 = vec![
        ChatMessage::text(ChatRole::System, "You are a concise, accurate assistant."),
        ChatMessage::text(
            ChatRole::User,
            "What is 17 * 23? Reply with just the number.",
        ),
        ChatMessage::text(ChatRole::Assistant, "391"),
        ChatMessage::text(ChatRole::User, "Add 9 to that. Reply with just the number."),
    ];
    let opts2 = GenerationOptions {
        max_tokens: 128,
        sampling: SamplingParams::greedy(),
        enable_thinking: false,
        ..GenerationOptions::default()
    };
    let sid2 = NemotronSessionId::new("real-math-2");
    let r2 = chat
        .generate_chat_stream_for_session(&sid2, &msgs2, &[], &opts2, None, |_| {})
        .expect("generate turn 2");
    println!(
        "Turn 2: cached={} / {}, text={:?}",
        r2.cached_prompt_tokens, r2.prompt_tokens, r2.text
    );
    assert!(
        r2.cached_prompt_tokens > 0,
        "expected prefix cache hit on turn 2, got cached={}",
        r2.cached_prompt_tokens
    );
    assert!(r2.text.contains("400"), "expected 400: {:?}", r2.text);

    // 3. Unload & verify GPU memory returns to baseline (allowing <= 4 MiB for one-time Metal 4 NAX
    //    driver PSO/command-queue pool initialization on first execution).
    let alloc_loaded = dev.current_allocated_bytes();
    assert!(
        alloc_loaded > 15 * 1024 * 1024 * 1024,
        "expected >15 GiB resident while loaded, got {alloc_loaded}"
    );
    dev.with_autoreleasepool(|| {
        drop(chat);
    });
    let alloc_after = dev.current_allocated_bytes();
    let delta = alloc_after.saturating_sub(alloc_before);
    assert!(
        delta <= 4 * 1024 * 1024,
        "GPU memory leak after unload: before={alloc_before}, loaded={alloc_loaded}, \
         after={alloc_after}, delta={delta}"
    );
}
