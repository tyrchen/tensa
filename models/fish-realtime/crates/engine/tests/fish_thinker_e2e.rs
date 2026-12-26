//! Standalone deep end-to-end integration tests for `fish-thinker` (Domain D33 of `clade:VP-50`).
//!
//! Covers `ThinkerStreamParser` regression locks (post-`</think>` newline stripping across
//! 1-char/2-char/random splits, bare `<function=...>` and XML/JSON `<tool_call>` parsing,
//! CJK/emoji UTF-8 safety, malformed recovery), `render_thinker_prompt` multimodal audio pads,
//! tool schemas, and thinking flag, `FishThinkerConfig` validation, and Metal GPU synthetic
//! `FishThinkerModel` prefill, decode, KV-reset, multi-clip splicing, cancellation, and error
//! paths.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use serde_json::json;
use tensa_fish_realtime::{
    audio_encoder::{FishAudioEncoderConfig, feat_extract_output_len, frames_available},
    thinker::{
        AUDIO_END_TOKEN_ID, AUDIO_START_TOKEN_ID, DEFAULT_PREFILL_CHUNK, FishThinkerConfig,
        FishThinkerError, FishThinkerTextConfig, GenerateOptions, ParsedToolCall, ThinkerMessage,
        ThinkerRopeParams, ThinkerStreamEvent, ThinkerStreamParser, render_thinker_prompt,
    },
};
use tokenizers::Tokenizer;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn build_synthetic_tokenizer() -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let specials = [
        ("<unk>", 0_u32),
        ("<|im_start|>", 1),
        ("<|im_end|>", 2),
        ("<|audio_start|>", 48),
        ("<|audio_end|>", 49),
        ("<|audio_pad|>", 50),
        ("<think>", 51),
        ("</think>", 52),
        ("<tool_call>", 53),
        ("</tool_call>", 54),
        ("<|pad|>", 62),
        ("<|eos|>", 63),
    ];
    let mut vocab = serde_json::Map::new();
    for &(tok, id) in &specials {
        vocab.insert(tok.to_owned(), json!(id));
    }
    let words = [
        ("system", 3_u32),
        ("user", 4),
        ("assistant", 5),
        ("hello", 6),
        ("world", 7),
        ("weather", 8),
        ("sunny", 9),
        ("today", 10),
        ("ok", 11),
        ("check", 12),
    ];
    for &(tok, id) in &words {
        vocab.insert(tok.to_owned(), json!(id));
    }
    for id in 13..48_u32 {
        vocab.insert(format!("w{id}"), json!(id));
    }
    for id in 55..62_u32 {
        vocab.insert(format!("w{id}"), json!(id));
    }
    let added: Vec<serde_json::Value> = specials
        .iter()
        .map(|&(tok, id)| {
            json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    let raw = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    })
    .to_string();
    Ok(Tokenizer::from_bytes(raw.as_bytes()).map_err(|e| format!("tokenizer build: {e}"))?)
}

fn collect_parsed(
    start_in_thinking: bool,
    chunks: &[&str],
) -> (String, String, Vec<ParsedToolCall>) {
    let mut p = ThinkerStreamParser::new_with_thinking(start_in_thinking);
    let mut thinking = String::new();
    let mut speak = String::new();
    let mut tools = Vec::new();
    let mut absorb = |evs: Vec<ThinkerStreamEvent>| {
        for ev in evs {
            match ev {
                ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
                ThinkerStreamEvent::SpeakDelta(s) => speak.push_str(&s),
                ThinkerStreamEvent::ToolCall(tc) => tools.push(tc),
            }
        }
    };
    for &ch in chunks {
        absorb(p.push(ch));
    }
    absorb(p.finish());
    (thinking, speak, tools)
}

fn valid_compact_thinker_config() -> FishThinkerConfig {
    FishThinkerConfig {
        audio_encoder_config: FishAudioEncoderConfig {
            num_mel_bins: 128,
            d_model: 128,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 256,
            downsample_hidden_size: 8,
            output_dim: 256,
            proj_hidden_dim: Some(128),
            n_window: 50,
            n_window_infer: 800,
            max_source_positions: 4096,
            pe_mode: "rope".to_owned(),
            rope_base: 10_000,
            attention_segment_mode: "sample".to_owned(),
            attention_window_size: Some([255, 0]),
            first_layer_attention_window_size: None,
            conv_block_limit: 500,
            scale_embedding: false,
        },
        text_config: FishThinkerTextConfig {
            hidden_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 64,
            layer_types: vec!["linear_attention".to_owned(), "full_attention".to_owned()],
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_experts: 32,
            num_experts_per_tok: 8,
            moe_intermediate_size: 128,
            shared_expert_intermediate_size: 128,
            attn_output_gate: true,
            layernorm_zero_centered_gamma: true,
            rms_norm_eps: 1e-6,
            rope_parameters: ThinkerRopeParams::default(),
            tie_word_embeddings: false,
        },
        audio_pad_token_id: 50,
        eos_token_id: 63,
        pad_token_id: 62,
    }
}

// ============================================================================
// A. ThinkerStreamParser Regression Locks, Edge Cases & UTF-8 (8)
// ============================================================================

#[test]
fn e2e_parser_post_think_newline_stripping_across_1char_2char_and_random_splits() {
    // Regression lock: leading \n / \r immediately following `</think>` MUST be stripped
    // identically whether delivered in 1 chunk, 1-char chunks, 2-char chunks, or adversarial splits
    // right between `</think>`, `\n`, and `\n`.
    let payloads = [
        ("Plan A</think>\n\nHello there.", "Plan A", "Hello there."),
        (
            "Plan B</think>\r\n\r\nSecond line\nKept.",
            "Plan B",
            "Second line\nKept.",
        ),
        ("Plan C</think>\n\n\n\r\nImmediate.", "Plan C", "Immediate."),
        ("No gap</think>Direct.", "No gap", "Direct."),
        ("Only think</think>\n\n", "Only think", ""),
    ];

    for (raw, exp_think, exp_speak) in payloads {
        // Batch baseline.
        let (bt, bs, _) = collect_parsed(true, &[raw]);
        assert_eq!(bt, exp_think);
        assert_eq!(bs, exp_speak);

        // 1-char streaming.
        let chars_owned: Vec<String> = raw.chars().map(|c| c.to_string()).collect();
        let chars_ref: Vec<&str> = chars_owned.iter().map(String::as_str).collect();
        let (t1, s1, _) = collect_parsed(true, &chars_ref);
        assert_eq!(t1, exp_think, "1-char thinking mismatch on {raw:?}");
        assert_eq!(s1, exp_speak, "1-char speak mismatch on {raw:?}");

        // 2-char streaming.
        let mut chunks2: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in raw.chars() {
            cur.push(ch);
            if cur.chars().count() == 2 {
                chunks2.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            chunks2.push(cur);
        }
        let ref2: Vec<&str> = chunks2.iter().map(String::as_str).collect();
        let (t2, s2, _) = collect_parsed(true, &ref2);
        assert_eq!(t2, exp_think);
        assert_eq!(s2, exp_speak);

        // Pseudo-random variable char-chunk widths [1, 3, 2, 5, 1, 1, 4].
        let widths = [1_usize, 3, 2, 5, 1, 1, 4];
        let mut chunks_r: Vec<String> = Vec::new();
        let mut iter = raw.chars();
        let mut step = 0_usize;
        loop {
            let take = widths[step % widths.len()];
            let part: String = iter.by_ref().take(take).collect();
            if part.is_empty() {
                break;
            }
            chunks_r.push(part);
            step += 1;
        }
        let ref_r: Vec<&str> = chunks_r.iter().map(String::as_str).collect();
        let (tr, sr, _) = collect_parsed(true, &ref_r);
        assert_eq!(tr, exp_think);
        assert_eq!(sr, exp_speak);
    }
}

#[test]
fn e2e_parser_preopened_thinking_vs_explicit_think_and_multiple_think_blocks() {
    // Explicit interleaved think blocks from Speak mode, including an empty `<think></think>`.
    let raw = "Intro <think>step1</think>\n\nMiddle <think></think>\nOutro";
    let (t, s, tools) = collect_parsed(false, &[raw]);
    assert_eq!(t, "step1");
    assert_eq!(s, "Intro Middle Outro");
    assert!(tools.is_empty());

    // Unclosed `<think>` flushes buffered thinking cleanly on finish() without leaking to speak.
    let (tu, su, _) = collect_parsed(false, &["Hi <thi", "nk>unfinished thought"]);
    assert_eq!(tu, "unfinished thought");
    assert_eq!(su, "Hi ");
}

#[test]
fn e2e_parser_xml_tool_call_all_param_types_and_multiline_strings() {
    let raw = concat!(
        "<tool_call>\n",
        "<function=search_docs>\n",
        "<parameter=query>\nline one\nline two\n</parameter>\n",
        "<parameter=exact>\ntrue\n</parameter>\n",
        "<parameter=include_archived>\nfalse\n</parameter>\n",
        "<parameter=cursor>\nnull\n</parameter>\n",
        "<parameter=filters>\n{\"lang\":\"zh\",\"tags\":[1,2]}\n</parameter>\n",
        "<parameter=ids>\n[\"a\",\"b\"]\n</parameter>\n",
        "<parameter=limit>\n42\n</parameter>\n",
        "</function>\n",
        "</tool_call>"
    );
    let chars: Vec<String> = raw.chars().map(|c| c.to_string()).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (t, s, calls) = collect_parsed(false, &refs);
    assert!(t.is_empty());
    assert!(s.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "search_docs");
    assert_eq!(calls[0].arguments["query"], "line one\nline two");
    assert_eq!(calls[0].arguments["exact"], true);
    assert_eq!(calls[0].arguments["include_archived"], false);
    assert_eq!(calls[0].arguments["cursor"], serde_json::Value::Null);
    assert_eq!(calls[0].arguments["filters"]["lang"], "zh");
    assert_eq!(calls[0].arguments["filters"]["tags"], json!([1, 2]));
    assert_eq!(calls[0].arguments["ids"], json!(["a", "b"]));
    assert_eq!(calls[0].arguments["limit"], "42");
}

#[test]
fn e2e_parser_bare_function_tag_without_tool_call_wrapper_and_multi_calls() {
    // 1. Bare `<function=...>...</function>` (when special `<tool_call>` tokens are stripped).
    let bare = "Checking <function=ping><parameter=host>localhost</parameter></function> done.";
    let chars: Vec<String> = bare.chars().map(|c| c.to_string()).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (_, speak, calls) = collect_parsed(false, &refs);
    assert_eq!(speak, "Checking  done.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ping");
    assert_eq!(calls[0].arguments["host"], "localhost");

    // 2. Multiple `<function=...>` calls inside a single `<tool_call>...</tool_call>`.
    let multi = concat!(
        "<tool_call>",
        "<function=first><parameter=x>1</parameter></function>",
        "<function=second><parameter=y>true</parameter></function>",
        "</tool_call>"
    );
    let (_, _, multi_calls) = collect_parsed(false, &[multi]);
    assert_eq!(multi_calls.len(), 2);
    assert_eq!(multi_calls[0].name, "first");
    assert_eq!(multi_calls[1].name, "second");
    assert_eq!(multi_calls[1].arguments["y"], true);
}

#[test]
fn e2e_parser_json_tool_call_with_and_without_arguments_and_nested_braces() {
    let raw = concat!(
        "<tool_call>{\"name\":\"get_time\"}</tool_call>",
        " and ",
        "<tool_call>{\"name\":\"schedule\",\"arguments\":{\"nested\":{\"msg\":\"hi \
         \\\"bob\\\"\",\"arr\":[1,2]}}}</tool_call>"
    );
    let chars: Vec<String> = raw.chars().map(|c| c.to_string()).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (_, speak, calls) = collect_parsed(false, &refs);
    assert_eq!(speak, " and ");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "get_time");
    assert_eq!(calls[0].arguments, json!({}));
    assert_eq!(calls[1].name, "schedule");
    assert_eq!(calls[1].arguments["nested"]["msg"], "hi \"bob\"");
    assert_eq!(calls[1].arguments["nested"]["arr"], json!([1, 2]));
}

#[test]
fn e2e_parser_malformed_and_partial_tool_calls_graceful_recovery() {
    // 1. Corrupt JSON + missing name + empty function name all recover without panicking and keep
    // trailing speakable text intact.
    let raw = concat!(
        "A ",
        "<tool_call>{broken json</tool_call>",
        "B ",
        "<tool_call>{\"arguments\":{\"k\":1}}</tool_call>",
        "C ",
        "<tool_call><function=></function></tool_call>",
        "D"
    );
    let (_, speak, calls) = collect_parsed(false, &[raw]);
    assert!(calls.is_empty());
    assert_eq!(speak, "A B C D");

    // 2. Unclosed `<tool_call><function=ok><parameter=a>1</parameter>` at EOF still parses what is
    // complete on finish().
    let (_, _, eof_calls) = collect_parsed(
        false,
        &["<tool_call><function=ok><parameter=a>1</parameter>"],
    );
    assert_eq!(eof_calls.len(), 1);
    assert_eq!(eof_calls[0].name, "ok");
    assert_eq!(eof_calls[0].arguments["a"], "1");
}

#[test]
fn e2e_parser_cjk_emoji_multibyte_utf8_and_false_tag_prefixes() {
    let raw =
        "你好世界🚀 <think>思考中🎧 a < b && c > d</think>\n\n<tool不是标签 <func测试 完成！🔥";
    let chars: Vec<String> = raw.chars().map(|c| c.to_string()).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();

    let (t1, s1, c1) = collect_parsed(false, &refs);
    let (tb, sb, cb) = collect_parsed(false, &[raw]);
    assert_eq!(t1, tb);
    assert_eq!(s1, sb);
    assert_eq!(c1, cb);
    assert_eq!(t1, "思考中🎧 a < b && c > d");
    assert_eq!(s1, "你好世界🚀 <tool不是标签 <func测试 完成！🔥");
}

#[test]
fn e2e_parser_finish_idempotence_and_empty_pushes() {
    let mut p = ThinkerStreamParser::default();
    assert!(p.push("").is_empty());
    assert!(p.push("<thi").is_empty()); // held as potential prefix of <think>
    let first = p.finish();
    assert_eq!(first, vec![ThinkerStreamEvent::SpeakDelta("<thi".into())]);
    // Calling finish() repeatedly must emit nothing further.
    assert!(p.finish().is_empty());
    assert!(p.finish().is_empty());
}

// ============================================================================
// B. render_thinker_prompt Multimodal, Tools & Config Validation (7)
// ============================================================================

#[test]
fn e2e_prompt_render_audio_turns_exact_pad_counts_and_multiple_clips() -> TestResult {
    let tok = build_synthetic_tokenizer()?;
    let clip1 = vec![0.1_f32; 8_000]; // 0.5 s
    let clip2 = vec![-0.1_f32; 19_200]; // 1.2 s
    let exp1 = feat_extract_output_len(frames_available(clip1.len()));
    let exp2 = feat_extract_output_len(frames_available(clip2.len()));

    let msgs = vec![
        ThinkerMessage::System("hello".into()),
        ThinkerMessage::UserAudio {
            pcm_16k: clip1,
            text_suffix: None,
        },
        ThinkerMessage::Assistant {
            content: "ok".into(),
            reasoning: None,
            tool_calls: Vec::new(),
        },
        ThinkerMessage::UserAudio {
            pcm_16k: clip2,
            text_suffix: Some("weather today".into()),
        },
    ];
    let rendered = render_thinker_prompt(&tok, &msgs, &[], 50, true)?;
    assert!(rendered.starts_in_thinking);
    assert_eq!(rendered.audio_clips_16k.len(), 2);
    assert_eq!(rendered.audio_clips_16k[0].len(), 8_000);
    assert_eq!(rendered.audio_clips_16k[1].len(), 19_200);

    let total_pads = rendered.token_ids.iter().filter(|&&id| id == 50).count();
    let total_starts = rendered.token_ids.iter().filter(|&&id| id == 48).count();
    let total_ends = rendered.token_ids.iter().filter(|&&id| id == 49).count();
    assert_eq!(total_pads, exp1 + exp2);
    assert_eq!(total_starts, 2);
    assert_eq!(total_ends, 2);
    Ok(())
}

#[test]
fn e2e_prompt_render_too_short_audio_skipped_gracefully() -> TestResult {
    let tok = build_synthetic_tokenizer()?;
    let msgs = vec![ThinkerMessage::UserAudio {
        pcm_16k: vec![0.2_f32; 200], // < 400 samples -> 0 STFT frames -> 0 audio tokens
        text_suffix: Some("hello world".into()),
    }];
    let rendered = render_thinker_prompt(&tok, &msgs, &[], 50, false)?;
    assert!(!rendered.starts_in_thinking);
    assert!(rendered.audio_clips_16k.is_empty());
    assert!(!rendered.token_ids.contains(&50));
    assert!(!rendered.token_ids.contains(&48));
    assert!(!rendered.token_ids.contains(&49));
    Ok(())
}

#[test]
fn e2e_prompt_render_tools_system_prompt_and_assistant_tool_call_history() -> TestResult {
    let tok = build_synthetic_tokenizer()?;
    let tools = vec![json!({
        "type": "function",
        "function": { "name": "get_weather", "parameters": { "type": "object" } }
    })];
    let msgs = vec![
        ThinkerMessage::System("be concise".into()),
        ThinkerMessage::UserText("weather".into()),
        ThinkerMessage::Assistant {
            content: "check".into(),
            reasoning: Some("need forecast".into()),
            tool_calls: vec![
                ParsedToolCall {
                    name: "get_weather".into(),
                    arguments: json!({"city": "SF", "metric": true}),
                },
                ParsedToolCall {
                    name: "get_time".into(),
                    arguments: json!({}),
                },
            ],
        },
        ThinkerMessage::ToolResult {
            content: "sunny".into(),
        },
        ThinkerMessage::ToolResult {
            content: "10:00".into(),
        },
    ];
    let rendered = render_thinker_prompt(&tok, &msgs, &tools, 50, true)?;
    // Two consecutive ToolResult turns coalesce into ONE `<|im_start|>user ... <|im_end|>` block:
    // total `<|im_start|>` count = system(1) + user(1) + assistant(1) + coalesced tool user(1) +
    // gen assistant(1) = 5!
    let im_starts = rendered.token_ids.iter().filter(|&&id| id == 1).count();
    assert_eq!(im_starts, 5, "consecutive tool results must coalesce");
    // Tool call XML emitted inside assistant turn includes `<tool_call>` (53) and `</tool_call>`
    // (54).
    assert!(rendered.token_ids.contains(&53));
    assert!(rendered.token_ids.contains(&54));
    Ok(())
}

#[test]
fn e2e_prompt_render_enable_thinking_true_vs_false_suffix_and_flag() -> TestResult {
    let tok = build_synthetic_tokenizer()?;
    let msgs = vec![ThinkerMessage::UserText("hello".into())];
    let r_on = render_thinker_prompt(&tok, &msgs, &[], 50, true)?;
    let r_off = render_thinker_prompt(&tok, &msgs, &[], 50, false)?;

    assert!(r_on.starts_in_thinking);
    assert!(!r_off.starts_in_thinking);
    // `enable_thinking=false` appends `<think>\n\n</think>\n\n` so it includes `</think>` (52)
    // whereas `enable_thinking=true` ends right after `<think>\n`.
    assert!(!r_on.token_ids.contains(&52));
    assert!(r_off.token_ids.contains(&52));
    assert!(r_off.token_ids.len() > r_on.token_ids.len());
    Ok(())
}

#[test]
fn e2e_prompt_render_tools_without_system_message_and_empty_messages() -> TestResult {
    let tok = build_synthetic_tokenizer()?;
    let tools = vec![json!({"name": "ping"})];

    // Tools without System message still emit a system turn + user turn + generation prompt (3
    // im_start).
    let with_tools = render_thinker_prompt(
        &tok,
        &[ThinkerMessage::UserText("ok".into())],
        &tools,
        50,
        true,
    )?;
    assert_eq!(
        with_tools.token_ids.iter().filter(|&&id| id == 1).count(),
        3
    );

    // Empty messages and no tools still emit generation prompt cleanly.
    let empty = render_thinker_prompt(&tok, &[], &[], 50, true)?;
    assert!(!empty.token_ids.is_empty());
    assert_eq!(empty.token_ids[0], 1); // <|im_start|>
    Ok(())
}

#[test]
fn e2e_thinker_config_validation_all_error_paths_and_defaults() -> TestResult {
    let dir = tempfile::tempdir()?;
    assert!(FishThinkerConfig::load_from_dir(dir.path()).is_err());

    std::fs::write(dir.path().join("config.json"), "{corrupt")?;
    assert!(FishThinkerConfig::load_from_dir(dir.path()).is_err());

    // Omitting optional top-level token IDs populates exact Fish Thinker defaults.
    let base = valid_compact_thinker_config();
    let minimal = json!({
        "audio_encoder_config": base.audio_encoder_config,
        "text_config": base.text_config
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string(&minimal)?,
    )?;
    let loaded = FishThinkerConfig::load_from_dir(dir.path())?;
    assert_eq!(loaded.audio_pad_token_id, 248_076);
    assert_eq!(loaded.eos_token_id, 248_046);
    assert_eq!(loaded.pad_token_id, 248_044);

    // Dimension / layer / MoE / nested audio errors.
    let mut bad_dim = base.clone();
    bad_dim.audio_encoder_config.output_dim = 128;
    assert!(matches!(
        bad_dim.validate(),
        Err(FishThinkerError::InvalidArg {
            field: "audio_encoder_config.output_dim",
            ..
        })
    ));

    let mut bad_layers = base.clone();
    bad_layers.text_config.layer_types.pop();
    assert!(bad_layers.validate().is_err());

    let mut bad_e = base.clone();
    bad_e.text_config.num_experts = 0;
    assert!(bad_e.validate().is_err());

    let mut bad_k = base.clone();
    bad_k.text_config.num_experts_per_tok = 0;
    assert!(bad_k.validate().is_err());

    let mut bad_audio = base;
    bad_audio.audio_encoder_config.pe_mode = "learned".to_owned();
    assert!(bad_audio.validate().is_err());
    Ok(())
}

#[test]
fn e2e_thinker_generate_options_and_parsed_tool_call_serde() -> TestResult {
    assert_eq!(DEFAULT_PREFILL_CHUNK, 64);
    assert_eq!(AUDIO_START_TOKEN_ID, 248_070);
    assert_eq!(AUDIO_END_TOKEN_ID, 248_071);

    let opts = GenerateOptions::default();
    assert_eq!(opts.max_new_tokens, 512);
    assert!(opts.stop_token_ids.is_empty());
    assert!(!opts.starts_in_thinking);

    let call = ParsedToolCall {
        name: "lookup".into(),
        arguments: json!({"id": 7, "tags": ["a", "b"]}),
    };
    let wire = serde_json::to_string(&call)?;
    let back: ParsedToolCall = serde_json::from_str(&wire)?;
    assert_eq!(back, call);
    Ok(())
}

// ============================================================================
// C. Metal GPU Synthetic FishThinkerModel Forward, Decode, Cache & Errors (5)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::TempDir;
    use tensa_fish_realtime::{
        audio_encoder::{feat_extract_output_len, frames_available},
        thinker::{
            DEFAULT_PREFILL_CHUNK, FishThinkerError, FishThinkerModel, GenerateOptions,
            ThinkerMessage, render_thinker_prompt,
        },
    };
    use tensa_metal::MetalContext;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn bf16_bytes(count: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = (((i as f32) * 0.019 + seed).sin()) * 0.02;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn u32_bytes(count: usize, val: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn f32_bytes(count: usize, val: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn build_synthetic_thinker_checkpoint() -> Result<TempDir, Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let cfg = super::valid_compact_thinker_config();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg)?,
        )?;
        // Also persist tokenizer.json so FishThinkerModel::load loads `model.tokenizer() == Some`.
        let tok = super::build_synthetic_tokenizer()?;
        tok.save(dir.path().join("tokenizer.json"), false)
            .map_err(|e| format!("save tokenizer: {e}"))?;

        let d_model = cfg.audio_encoder_config.d_model;
        let ds = cfg.audio_encoder_config.downsample_hidden_size;
        let conv_out_in = cfg.audio_encoder_config.conv_out_in_dim();
        let hidden_size = cfg.text_config.hidden_size;
        let num_experts = cfg.text_config.num_experts;
        let moe_inter = cfg.text_config.moe_intermediate_size;
        let shared_inter = cfg.text_config.shared_expert_intermediate_size;
        let vocab_size = cfg.text_config.vocab_size;

        let mut storage: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let add_bf16 = |s: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                        name: &str,
                        shape: Vec<usize>,
                        seed: f32| {
            let elems: usize = shape.iter().product();
            s.insert(
                name.to_owned(),
                (Dtype::BF16, shape, bf16_bytes(elems, seed)),
            );
        };

        // Audio encoder.
        add_bf16(
            &mut storage,
            "audio_encoder.conv2d1.weight",
            vec![ds, 1, 3, 3],
            0.1,
        );
        add_bf16(&mut storage, "audio_encoder.conv2d1.bias", vec![ds], 0.2);
        add_bf16(
            &mut storage,
            "audio_encoder.conv2d2.weight",
            vec![ds, ds, 3, 3],
            0.3,
        );
        add_bf16(&mut storage, "audio_encoder.conv2d2.bias", vec![ds], 0.4);
        add_bf16(
            &mut storage,
            "audio_encoder.conv2d3.weight",
            vec![ds, ds, 3, 3],
            0.5,
        );
        add_bf16(&mut storage, "audio_encoder.conv2d3.bias", vec![ds], 0.6);
        add_bf16(
            &mut storage,
            "audio_encoder.conv_out.weight",
            vec![d_model, conv_out_in],
            0.7,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn_layer_norm.weight",
            vec![d_model],
            0.8,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn_layer_norm.bias",
            vec![d_model],
            0.9,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn.q_proj.weight",
            vec![d_model, d_model],
            1.0,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn.q_proj.bias",
            vec![d_model],
            1.1,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn.k_proj.weight",
            vec![d_model, d_model],
            1.2,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn.k_proj.bias",
            vec![d_model],
            1.3,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn.v_proj.weight",
            vec![d_model, d_model],
            1.4,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn.v_proj.bias",
            vec![d_model],
            1.5,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn.out_proj.weight",
            vec![d_model, d_model],
            1.6,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.self_attn.out_proj.bias",
            vec![d_model],
            1.7,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.final_layer_norm.weight",
            vec![d_model],
            1.8,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.final_layer_norm.bias",
            vec![d_model],
            1.9,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.fc1.weight",
            vec![256, d_model],
            2.0,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.fc1.bias",
            vec![256],
            2.1,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.fc2.weight",
            vec![d_model, 256],
            2.2,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.layers.0.fc2.bias",
            vec![d_model],
            2.3,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.ln_post.weight",
            vec![d_model],
            2.4,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.ln_post.bias",
            vec![d_model],
            2.5,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.proj1.weight",
            vec![d_model, d_model],
            2.6,
        );
        add_bf16(&mut storage, "audio_encoder.proj1.bias", vec![d_model], 2.7);
        add_bf16(
            &mut storage,
            "audio_encoder.proj2.weight",
            vec![hidden_size, d_model],
            2.8,
        );
        add_bf16(
            &mut storage,
            "audio_encoder.proj2.bias",
            vec![hidden_size],
            2.9,
        );

        let lm = "language_model.model";
        add_bf16(
            &mut storage,
            &format!("{lm}.embed_tokens.weight"),
            vec![vocab_size, hidden_size],
            3.0,
        );
        add_bf16(
            &mut storage,
            &format!("{lm}.norm.weight"),
            vec![hidden_size],
            3.1,
        );
        add_bf16(
            &mut storage,
            "language_model.lm_head.weight",
            vec![vocab_size, hidden_size],
            3.2,
        );

        let add_moe =
            |s: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>, lp: &str, seed: f32| {
                add_bf16(
                    s,
                    &format!("{lp}.mlp.gate.weight"),
                    vec![num_experts, hidden_size],
                    seed,
                );
                s.insert(
                    format!("{lp}.mlp.switch_mlp.gate_proj.weight"),
                    (
                        Dtype::U32,
                        vec![num_experts, moe_inter, hidden_size / 8],
                        u32_bytes(num_experts * moe_inter * (hidden_size / 8), 0x8888_8888),
                    ),
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.gate_proj.scales"),
                    vec![num_experts, moe_inter, hidden_size / 64],
                    seed + 0.1,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.gate_proj.biases"),
                    vec![num_experts, moe_inter, hidden_size / 64],
                    seed + 0.2,
                );
                s.insert(
                    format!("{lp}.mlp.switch_mlp.up_proj.weight"),
                    (
                        Dtype::U32,
                        vec![num_experts, moe_inter, hidden_size / 8],
                        u32_bytes(num_experts * moe_inter * (hidden_size / 8), 0x7777_7777),
                    ),
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.up_proj.scales"),
                    vec![num_experts, moe_inter, hidden_size / 64],
                    seed + 0.3,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.up_proj.biases"),
                    vec![num_experts, moe_inter, hidden_size / 64],
                    seed + 0.4,
                );
                s.insert(
                    format!("{lp}.mlp.switch_mlp.down_proj.weight"),
                    (
                        Dtype::U32,
                        vec![num_experts, hidden_size, moe_inter / 8],
                        u32_bytes(num_experts * hidden_size * (moe_inter / 8), 0x6666_6666),
                    ),
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.down_proj.scales"),
                    vec![num_experts, hidden_size, moe_inter / 64],
                    seed + 0.5,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.switch_mlp.down_proj.biases"),
                    vec![num_experts, hidden_size, moe_inter / 64],
                    seed + 0.6,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                    vec![shared_inter, hidden_size],
                    seed + 0.7,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                    vec![shared_inter, hidden_size],
                    seed + 0.8,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                    vec![hidden_size, shared_inter],
                    seed + 0.9,
                );
                add_bf16(
                    s,
                    &format!("{lp}.mlp.shared_expert_gate.weight"),
                    vec![1, hidden_size],
                    seed + 1.0,
                );
            };

        // Layer 0: GDN + MoE.
        let l0 = format!("{lm}.layers.0");
        let qkv_dim = (2 * 2 + 4) * 128;
        let z_dim = 4 * 128;
        add_bf16(
            &mut storage,
            &format!("{l0}.input_layernorm.weight"),
            vec![hidden_size],
            4.0,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.in_proj_qkv.weight"),
            vec![qkv_dim, hidden_size],
            4.1,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.in_proj_z.weight"),
            vec![z_dim, hidden_size],
            4.2,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.in_proj_b.weight"),
            vec![4, hidden_size],
            4.3,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.in_proj_a.weight"),
            vec![4, hidden_size],
            4.4,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.conv1d.weight"),
            vec![qkv_dim, 1, 4],
            4.5,
        );
        storage.insert(
            format!("{l0}.linear_attn.A_log"),
            (Dtype::F32, vec![4], f32_bytes(4, 0.0)),
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.dt_bias"),
            vec![4],
            4.6,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.norm.weight"),
            vec![128],
            4.7,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.linear_attn.out_proj.weight"),
            vec![hidden_size, z_dim],
            4.8,
        );
        add_bf16(
            &mut storage,
            &format!("{l0}.post_attention_layernorm.weight"),
            vec![hidden_size],
            4.9,
        );
        add_moe(&mut storage, &l0, 5.0);

        // Layer 1: GQA + MoE.
        let l1 = format!("{lm}.layers.1");
        add_bf16(
            &mut storage,
            &format!("{l1}.input_layernorm.weight"),
            vec![hidden_size],
            6.0,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.q_proj.weight"),
            vec![4 * 256 * 2, hidden_size],
            6.1,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.k_proj.weight"),
            vec![2 * 256, hidden_size],
            6.2,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.v_proj.weight"),
            vec![2 * 256, hidden_size],
            6.3,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.q_norm.weight"),
            vec![256],
            6.4,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.k_norm.weight"),
            vec![256],
            6.5,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.self_attn.o_proj.weight"),
            vec![hidden_size, 4 * 256],
            6.6,
        );
        add_bf16(
            &mut storage,
            &format!("{l1}.post_attention_layernorm.weight"),
            vec![hidden_size],
            6.7,
        );
        add_moe(&mut storage, &l1, 7.0);

        let views: BTreeMap<String, TensorView<'_>> = storage
            .iter()
            .map(|(k, (dt, shape, bytes))| {
                let tv = TensorView::new(*dt, shape.clone(), bytes)
                    .unwrap_or_else(|e| panic!("view {k}: {e}"));
                (k.clone(), tv)
            })
            .collect();
        safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))?;
        Ok(dir)
    }

    fn load_model() -> Result<(TempDir, FishThinkerModel<MetalContext>), Box<dyn std::error::Error>>
    {
        let dir = build_synthetic_thinker_checkpoint()?;
        let dev = Arc::new(MetalContext::new()?);
        let model = FishThinkerModel::load(dev, dir.path())?;
        Ok((dir, model))
    }

    #[test]
    fn e2e_metal_thinker_text_only_prefill_decode_step_and_kv_reset_determinism() -> TestResult {
        let (_dir, model) = load_model()?;
        assert!(model.memory_bytes() > 0);
        assert!(model.tokenizer().is_some());

        let mut cache = model.new_cache(128)?;
        let prompt = [1_u32, 4, 6, 7, 2, 1, 5];

        let t0_a = model.prefill_multimodal(&mut cache, &prompt, &[])?;
        assert_eq!(cache.seq_len(), prompt.len());
        let t1_a = model.decode_step(&mut cache, t0_a)?;
        let t2_a = model.decode_step(&mut cache, t1_a)?;
        assert_eq!(cache.seq_len(), prompt.len() + 2);

        // Reset cache -> identical prompt produces bit-identical greedy decode trajectory!
        cache.reset(model.device().as_ref())?;
        assert_eq!(cache.seq_len(), 0);
        let t0_b = model.prefill_multimodal(&mut cache, &prompt, &[])?;
        let t1_b = model.decode_step(&mut cache, t0_b)?;
        let t2_b = model.decode_step(&mut cache, t1_b)?;
        assert_eq!((t0_a, t1_a, t2_a), (t0_b, t1_b, t2_b));
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_multi_clip_audio_splice_and_chunked_prefill_across_boundary() -> TestResult
    {
        let (_dir, model) = load_model()?;
        let mut cache = model.new_cache(256)?;
        let pad = model.config().audio_pad_token_id;

        let clip1: Vec<f32> = (0..4_000)
            .map(|i| ((i as f32) * 0.02).sin() * 0.2)
            .collect();
        let clip2: Vec<f32> = (0..6_000)
            .map(|i| ((i as f32) * 0.04).cos() * 0.2)
            .collect();
        let n1 = feat_extract_output_len(frames_available(clip1.len()));
        let n2 = feat_extract_output_len(frames_available(clip2.len()));

        // Force total prompt > DEFAULT_PREFILL_CHUNK (64) so clip2 spans across chunk boundary!
        let mut prompt = vec![1_u32; DEFAULT_PREFILL_CHUNK - 2];
        prompt.extend(std::iter::repeat_n(pad, n1));
        prompt.extend([6_u32, 7]);
        prompt.extend(std::iter::repeat_n(pad, n2));
        prompt.push(2);
        assert!(prompt.len() > DEFAULT_PREFILL_CHUNK);

        let tok_a = model.prefill_multimodal(&mut cache, &prompt, &[&clip1, &clip2])?;
        assert_eq!(cache.seq_len(), prompt.len());
        assert!(tok_a < model.config().text_config.vocab_size as u32);

        // Deterministic on second clean run.
        cache.reset(model.device().as_ref())?;
        let tok_b = model.prefill_multimodal(&mut cache, &prompt, &[&clip1, &clip2])?;
        assert_eq!(tok_a, tok_b);
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_generate_stream_stop_token_and_mid_stream_cancellation() -> TestResult {
        let (_dir, model) = load_model()?;
        let mut cache = model.new_cache(128)?;
        let prompt = [1_u32, 4, 6, 2, 1, 5];

        // Probe first greedy token.
        let first_tok = model.prefill_multimodal(&mut cache, &prompt, &[])?;
        cache.reset(model.device().as_ref())?;

        // 1. Adding `first_tok` to `stop_token_ids` terminates immediately with 0 generated tokens.
        let cancel = AtomicBool::new(false);
        let opts_stop = GenerateOptions {
            max_new_tokens: 6,
            stop_token_ids: vec![first_tok],
            starts_in_thinking: false,
        };
        let stopped =
            model.generate_stream(&mut cache, &prompt, &[], &opts_stop, &cancel, |_| {})?;
        assert!(stopped.is_empty());

        // 2. Setting cancel mid-stream inside `on_event` halts decoding early.
        cache.reset(model.device().as_ref())?;
        let mid_cancel = AtomicBool::new(false);
        let opts_run = GenerateOptions {
            max_new_tokens: 8,
            stop_token_ids: Vec::new(),
            starts_in_thinking: false,
        };
        let mut events_seen = 0_usize;
        let generated =
            model.generate_stream(&mut cache, &prompt, &[], &opts_run, &mid_cancel, |_| {
                events_seen += 1;
                mid_cancel.store(true, Ordering::Release);
            })?;
        assert!(generated.len() <= 8);
        if events_seen > 0 {
            assert!(generated.len() < 8, "mid-stream cancel should abort early");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_error_paths_empty_prompt_audio_pad_mismatch_and_cache_overflow()
    -> TestResult {
        let (_dir, model) = load_model()?;
        let mut cache = model.new_cache(16)?;
        let pad = model.config().audio_pad_token_id;

        // 1. Empty prompt rejected.
        assert!(matches!(
            model.prefill_multimodal(&mut cache, &[], &[]),
            Err(FishThinkerError::InvalidArg {
                field: "token_ids",
                ..
            })
        ));

        // 2. Audio pad count mismatch rejected (0 clips vs 2 pad tokens, and 1 clip vs 1 pad).
        assert!(matches!(
            model.prefill_multimodal(&mut cache, &[1, pad, pad, 2], &[]),
            Err(FishThinkerError::InvalidArg {
                field: "audio_pad_token_id",
                ..
            })
        ));
        let clip = vec![0.1_f32; 4_000];
        assert!(matches!(
            model.prefill_multimodal(&mut cache, &[1, pad, 2], &[&clip]),
            Err(FishThinkerError::InvalidArg {
                field: "audio_pad_token_id",
                ..
            })
        ));

        // 3. Prompt exceeding max_ctx=16 rejected with DecodeState.
        let too_long = vec![1_u32; 17];
        assert!(matches!(
            model.prefill_multimodal(&mut cache, &too_long, &[]),
            Err(FishThinkerError::DecodeState(_))
        ));

        // 4. Fill cache to exact max_ctx=16, then next decode_step overflows with DecodeState.
        let exact = vec![1_u32; 16];
        let tok = model.prefill_multimodal(&mut cache, &exact, &[])?;
        assert_eq!(cache.seq_len(), 16);
        assert!(matches!(
            model.decode_step(&mut cache, tok),
            Err(FishThinkerError::DecodeState(_))
        ));
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_render_prompt_to_generate_stream_full_pipeline() -> TestResult {
        let (_dir, model) = load_model()?;
        let tok = model.tokenizer().ok_or("expected tokenizer")?;
        let pcm: Vec<f32> = (0..6_400)
            .map(|i| ((i as f32) * 0.03).sin() * 0.2)
            .collect();

        let rendered = render_thinker_prompt(
            tok,
            &[
                ThinkerMessage::System("hello".into()),
                ThinkerMessage::UserAudio {
                    pcm_16k: pcm,
                    text_suffix: Some("weather".into()),
                },
            ],
            &[],
            model.config().audio_pad_token_id,
            true,
        )?;
        let audio_refs: Vec<&[f32]> = rendered.audio_clips_16k.iter().map(Vec::as_slice).collect();
        assert_eq!(audio_refs.len(), 1);

        let mut cache = model.new_cache(256)?;
        let cancel = AtomicBool::new(false);
        let opts = GenerateOptions {
            max_new_tokens: 4,
            stop_token_ids: Vec::new(),
            starts_in_thinking: rendered.starts_in_thinking,
        };
        let mut events = Vec::new();
        let generated = model.generate_stream(
            &mut cache,
            &rendered.token_ids,
            &audio_refs,
            &opts,
            &cancel,
            |ev| events.push(ev),
        )?;
        assert!(generated.len() <= 4);
        assert_eq!(
            cache.seq_len(),
            rendered.token_ids.len() + generated.len().saturating_sub(1)
        );
        Ok(())
    }
}
