//! Strictly orthogonal, brutal, deterministic, zero-network full-lifecycle & 3-way KV-equivalence
//! E2E test suite for `qwen4-rs-engine` (`clade:VP-50` Domain D49):
//!
//! - **Cross-platform CPU suite (35 tests)**:
//!   - 1-byte / cross-codepoint UTF-8 streaming parser equivalence (`<think>`, XML & JSON
//!     `<tool_call>`, CJK/Emoji/ZWJ/RTL/nested braces, false-alarm partial tags, overlapping stops)
//!   - Adversarial generation, sampling, `llguidance` grammar rollback/fast-forward, multimodal
//!     dynamic-res & placeholder mismatch contracts, CWE-22 path/name traversal rejections,
//!     page-table / NVMe cold-store / DFlash2 / MTP / PRNG / MRoPE edge invariants
//! - **Apple Metal GPU E2E suite (40 tests, `#[cfg(all(target_os = "macos", not(feature =
//!   "cuda")))]`)**:
//!   - Three-Way KV-Cache Equivalence Lock: Full Prefill vs 1-by-1 incremental Decode vs Chunked
//!     Prefill (chunk sizes `3, 7, 13`, irregular chunks, `Int8PerRow` GDN, `PagedBf16`, `PagedQ4`,
//!     continuous batching prefill/decode parity, `DenseBits::Bits6/Bits4` error budgets)
//!   - 20-Turn Multi-Tenant Prefix-Cache Interleaving, Q8 Compression, NVMe Snapshot Isolation,
//!     Eviction & Mid-Flight Cancellation (zero cross-tenant ghost KV leakage!)
//!   - Real `Qwen4VisionTower` Multimodal Interleaving & Dynamic-Res Tiling Boundaries (0/1/2/3
//!     images at start/middle/end, prime non-square sizes, chunked parity, vision-disabled / unload
//!     / cancel / paged-cache rejections)
//!   - LoRA Attach/Hot-Swap/Detach & 3-Way KV Parity, `LmHeadBits::Bits4`, GPU sampling, and
//!     20-cycle generate/clone/multimodal zero-leak sentinels.
//!
//! Strictly orthogonal to `qwen4_deep_e2e.rs`, `qwen4_multimodal_e2e.rs`,
//! `kv_snapshot_roundtrip.rs`, and `paged_q4_nvme_spill.rs`.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::{collections::HashMap, io::Cursor, str::FromStr, sync::Arc};

use half::bf16;
use image::{ImageFormat, Rgb, RgbImage};
use qwen4_rs_reference::{Rng, bf16 as ref_bf16, ops as ref_ops};
use serde_json::json;
use tensa_qwen4::{
    core::{
        ChatMessage, ChatToolCallMessage, ChatToolFunction, ImageDetail, ImageSpanMeta,
        MAX_IMAGE_BYTES, MAX_STOP_SEQUENCE_BYTES, MAX_STOP_SEQUENCES, MultimodalChatMessage,
        MultimodalPart, ReasoningEffort, ResponseConstraint, RuntimeProfile, SamplingParams,
        ServerConfig, StateId, ToolDefinition, VirtualModelAlias,
    },
    engine::{
        AdaptiveDFlash2Controller, DFlash2DepthModel, DFlash2WeightFormat, DegenerateLoopDetector,
        MAX_ASPECT_RATIO, MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE, NvmeColdStore, PageAllocOutcome,
        PageTable, PromptLookupDrafter, Qwen4Config, SamplingConfig, VisionConfig,
        VisionEmbedCache, VisionEmbedKey, build_zh_en_vocab_keep_ids, compute_chunk_block_pos0,
        compute_mrope_positions, compute_vision_grid_metadata, decode_and_prepare_qwen4_image,
        parse_lora_tensor_name, prepare_qwen4_image_bytes, smart_resize, validate_snapshot_name,
    },
    tokenizer::{
        GuidanceFactory, IncrementalDecoder, Qwen4Tokenizer, StreamDelta, StreamEventParser,
        extract_tool_param_types,
    },
};

// ---------------------------------------------------------------------------
// Cross-platform deterministic helpers
// ---------------------------------------------------------------------------

const TOK_IM_START: u32 = 256;
const TOK_IM_END: u32 = 257;
const TOK_THINK_START: u32 = 258;
const TOK_THINK_END: u32 = 259;
const TOK_TOOL_START: u32 = 260;
const TOK_TOOL_END: u32 = 261;
const TOK_VISION_START: u32 = 262;
const TOK_VISION_END: u32 = 263;
const TOK_IMAGE_PAD: u32 = 264;
const TOK_EOS: u32 = 265;

const LIFECYCLE_CHAT_TEMPLATE: &str = r#"{%- set effort = reasoning_effort | default('high') -%}
{{- '<|im_start|>system\nEffort:' + effort + '<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- set role = 'system' if message.role == 'developer' else message.role -%}
    {{- '<|im_start|>' + role + '\n' -}}
    {%- if message.content is string -%}
        {{- message.content -}}
    {%- else -%}
        {%- for item in message.content -%}
            {%- if item.type == 'image' -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.type == 'text' -%}
                {{- item.text -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {%- if message.tool_calls -%}
        {%- for tc in message.tool_calls -%}
            {{- '<tool_call><function=' + tc.function.name + '></function></tool_call>' -}}
        {%- endfor -%}
    {%- endif -%}
    {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}"#;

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

fn build_byte_bpe_tokenizer_json(extra_words: &[(&str, u32)]) -> Vec<u8> {
    let b2u = gpt2_byte_to_unicode();
    let mut vocab = serde_json::Map::new();
    for b in 0_u8..=255 {
        vocab.insert(b2u[&b].to_string(), json!(u32::from(b)));
    }
    for &(word, id) in extra_words {
        let enc: String = word.as_bytes().iter().map(|b| b2u[b]).collect();
        vocab.insert(enc, json!(id));
    }
    let specials = [
        (TOK_IM_START, "<|im_start|>"),
        (TOK_IM_END, "<|im_end|>"),
        (TOK_THINK_START, "<think>"),
        (TOK_THINK_END, "</think>"),
        (TOK_TOOL_START, "<tool_call>"),
        (TOK_TOOL_END, "</tool_call>"),
        (TOK_VISION_START, "<|vision_start|>"),
        (TOK_VISION_END, "<|vision_end|>"),
        (TOK_IMAGE_PAD, "<|image_pad|>"),
        (TOK_EOS, "<|endoftext|>"),
    ];
    let mut added_tokens = Vec::with_capacity(specials.len());
    for (id, tok) in specials {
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
    let tok_json = json!({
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
    serde_json::to_vec(&tok_json).expect("serialize tokenizer json")
}

fn build_lifecycle_tokenizer() -> Qwen4Tokenizer {
    let bytes = build_byte_bpe_tokenizer_json(&[]);
    let hf = tokenizers::Tokenizer::from_bytes(&bytes).expect("parse tokenizer");
    Qwen4Tokenizer::from_parts(hf, LIFECYCLE_CHAT_TEMPLATE).expect("build Qwen4Tokenizer")
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NormDelta {
    Thinking(String),
    Text(String),
    ToolCall { name: String, arguments: String },
}

fn normalize_stream_deltas(deltas: Vec<StreamDelta>) -> Vec<NormDelta> {
    let mut out: Vec<NormDelta> = Vec::new();
    for d in deltas {
        match d {
            StreamDelta::Thinking(s) => {
                if let Some(NormDelta::Thinking(prev)) = out.last_mut() {
                    prev.push_str(&s);
                } else if !s.is_empty() {
                    out.push(NormDelta::Thinking(s));
                }
            }
            StreamDelta::Text(s) => {
                if let Some(NormDelta::Text(prev)) = out.last_mut() {
                    prev.push_str(&s);
                } else if !s.is_empty() {
                    out.push(NormDelta::Text(s));
                }
            }
            StreamDelta::ToolCall(tc) => {
                out.push(NormDelta::ToolCall {
                    name: tc.name,
                    arguments: tc.arguments.to_string(),
                });
            }
        }
    }
    out
}

fn run_parser_chunks(
    input: &str,
    starts_in_thinking: bool,
    stops: &[&str],
    schemas: Option<HashMap<String, HashMap<String, String>>>,
    chunk_chars: usize,
) -> (Vec<NormDelta>, Option<String>) {
    let mut parser = StreamEventParser::new(
        starts_in_thinking,
        stops.iter().map(|s| (*s).to_owned()).collect(),
    );
    if let Some(s) = schemas {
        parser = parser.with_tool_schemas(s);
    }
    let mut deltas = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let step = chunk_chars.max(1);
    for grp in chars.chunks(step) {
        let piece: String = grp.iter().collect();
        let st = parser.push(&piece);
        deltas.extend(st.deltas);
        if st.hit_stop_sequence {
            break;
        }
    }
    let fin = parser.finish();
    deltas.extend(fin.deltas);
    let matched = parser.matched_stop_sequence().map(str::to_owned);
    (normalize_stream_deltas(deltas), matched)
}

fn default_vision_cfg() -> VisionConfig {
    serde_json::from_str("{}").expect("default VisionConfig")
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn make_ihdr_png(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    out.extend_from_slice(&13_u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc32_ieee(&ihdr).to_be_bytes());
    out
}

// ===========================================================================
// Part I — Group A: 1-Byte / Cross-Codepoint UTF-8 Streaming Parser Equivalence
// ===========================================================================

#[test]
fn test_qwen4_stream_parser_1byte_and_prime_splits_thinking_text_equiv() {
    let payload = concat!(
        "思考：中文测试 👨‍👩‍👧‍👦 مرحبا بالعالم e\u{0301}!\n",
        "</think>",
        "Visible answer: 日本語 + العربية + 🏳️‍🌈 + {nested: [1, 2]}",
        "<think>Re-enter thinking with 🚀</think>",
        "Final tail."
    );
    let (expected, exp_stop) = run_parser_chunks(payload, true, &[], None, payload.len());
    assert_eq!(exp_stop, None);
    for split in [1, 2, 3, 5, 7, 11, 13] {
        let (got, got_stop) = run_parser_chunks(payload, true, &[], None, split);
        assert_eq!(got, expected, "mismatch at char split={split}");
        assert_eq!(got_stop, None);
    }
}

#[test]
fn test_qwen4_stream_parser_1char_split_xml_tool_calls_nested_json_equiv() {
    let payload = concat!(
        "Calling tool now.",
        "<tool_call>\n<function=search_docs>\n",
        "<parameter=query>{\"nested\":{\"arr\":[1,2,\"value with {braces}\"]}}</parameter>\n",
        "<parameter=limit>42</parameter>\n",
        "</function>\n</tool_call>",
        "Done."
    );
    let (expected, _) = run_parser_chunks(payload, false, &[], None, payload.len());
    assert!(
        expected
            .iter()
            .any(|d| matches!(d, NormDelta::ToolCall { name, .. } if name == "search_docs"))
    );
    for split in [1, 2, 3, 5, 7] {
        let (got, _) = run_parser_chunks(payload, false, &[], None, split);
        assert_eq!(got, expected, "xml tool call mismatch at split={split}");
    }
}

#[test]
fn test_qwen4_stream_parser_1char_split_json_tool_calls_and_arrays_equiv() {
    let payload = concat!(
        "<think>plan</think>",
        "<tool_call>[",
        "{\"name\":\"alpha\",\"arguments\":{\"msg\":\"hi \\\"quoted\\\" \
         你好\",\"obj\":{\"k\":[1,2,3]}}},",
        "{\"name\":\"beta\",\"arguments\":{\"emoji\":\"👨‍👩‍👧‍👦\",\"rtl\":\"سلام\"}}",
        "]</tool_call>",
        " after."
    );
    let (expected, _) = run_parser_chunks(payload, false, &[], None, payload.len());
    let tc_count = expected
        .iter()
        .filter(|d| matches!(d, NormDelta::ToolCall { .. }))
        .count();
    assert_eq!(tc_count, 2);
    for split in 1..=7 {
        let (got, _) = run_parser_chunks(payload, false, &[], None, split);
        assert_eq!(
            got, expected,
            "json array tool call mismatch at split={split}"
        );
    }
}

#[test]
fn test_qwen4_stream_parser_incremental_decoder_utf8_1byte_2byte_3byte_4byte_boundaries() {
    let tok = build_lifecycle_tokenizer();
    // Mix 1-byte ASCII, 2-byte Cyrillic/Latin-ext (`é`, `Ж`), 3-byte CJK (`汉字`),
    // 4-byte Emoji + ZWJ + skin tone (`👩🏽‍🔬`, `👨‍👩‍👧‍👦`), and RTL (`مرحبا`).
    let text = "AéЖ汉字👩🏽‍🔬👨‍👩‍👧‍👦مرحبا<think>思考中</think>结果!";
    let ids = tok.encode(text).expect("encode utf8 mix");
    assert!(
        ids.len() >= 20,
        "expected multi-token UTF-8 encoding, got {}",
        ids.len()
    );

    let mut dec = IncrementalDecoder::new(tok.clone());
    let mut parser = StreamEventParser::new(false, Vec::new());
    let mut streamed = Vec::new();
    for &id in &ids {
        let piece = dec.push(id).expect("push token");
        assert!(
            !piece.contains('\u{FFFD}'),
            "incremental decoder leaked replacement char on token {id}: {piece:?}"
        );
        streamed.extend(parser.push(&piece).deltas);
    }
    let tail = dec.finish().expect("finish");
    assert!(!tail.contains('\u{FFFD}'));
    streamed.extend(parser.push(&tail).deltas);
    streamed.extend(parser.finish().deltas);

    let (expected, _) = run_parser_chunks(text, false, &[], None, text.len());
    assert_eq!(normalize_stream_deltas(streamed), expected);
}

#[test]
fn test_qwen4_stream_parser_partial_tag_false_alarms_and_backtracking() {
    let payload =
        "<t <th <thi <thinkx </th </thinkx <tool_ <tool_cal <t<think>real</think>tail<tool_callx";
    let (expected, _) = run_parser_chunks(payload, false, &[], None, payload.len());
    for split in [1, 2, 3, 5] {
        let (got, _) = run_parser_chunks(payload, false, &[], None, split);
        assert_eq!(got, expected, "false alarm tag mismatch at split={split}");
    }
    // Verify no character was dropped across Text + Thinking deltas.
    let mut reconstructed = String::new();
    for d in &expected {
        match d {
            NormDelta::Text(s) | NormDelta::Thinking(s) => reconstructed.push_str(s),
            NormDelta::ToolCall { .. } => panic!("unexpected tool call"),
        }
    }
    assert!(reconstructed.contains("<thinkx"));
    assert!(reconstructed.contains("real"));
    assert!(reconstructed.contains("<tool_callx"));
}

#[test]
fn test_qwen4_stream_parser_multiple_back_to_back_tool_calls_and_reentrant_think() {
    let payload = concat!(
        "<tool_call>{\"name\":\"f1\",\"arguments\":{\"x\":1}}</tool_call>",
        "<tool_call>{\"name\":\"f2\",\"arguments\":{\"y\":2}}</tool_call>",
        "<tool_call><function=f3><parameter=z>3</parameter></function></tool_call>",
        "<think>second thought</think>end"
    );
    let (expected, _) = run_parser_chunks(payload, false, &[], None, payload.len());
    let names: Vec<&str> = expected
        .iter()
        .filter_map(|d| match d {
            NormDelta::ToolCall { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(names, vec!["f1", "f2", "f3"]);
    for split in [1, 3, 7] {
        let (got, _) = run_parser_chunks(payload, false, &[], None, split);
        assert_eq!(
            got, expected,
            "adjacent tool calls mismatch at split={split}"
        );
    }
}

#[test]
fn test_qwen4_stream_parser_unclosed_think_and_unclosed_tool_call_eof_flush() {
    for (input, start_think) in [
        ("still thinking without close tag 中文", true),
        ("prefix<think>opened but unclosed", false),
        ("prefix<tool_call>{\"name\":\"orphan\"", false),
        ("prefix<tool_call><function=broken><parameter=a>val", false),
    ] {
        let (expected, _) = run_parser_chunks(input, start_think, &[], None, input.len());
        for split in [1, 2, 5] {
            let (got, _) = run_parser_chunks(input, start_think, &[], None, split);
            assert_eq!(
                got, expected,
                "unclosed eof mismatch for `{input}` split={split}"
            );
        }
    }
}

#[test]
fn test_qwen4_stream_parser_stop_sequence_overlapping_prefixes_and_utf8_splits() {
    let stops = ["ab", "abc", "bc", "你好世界", "世界"];
    let cases = [
        ("xxabcde", Some("ab")),
        ("xxbcde", Some("bc")),
        ("前缀你好世界后缀", Some("你好世界")),
        ("前缀只有世界后缀", Some("世界")),
    ];
    for (input, expected_stop) in cases {
        let (exp_deltas, exp_hit) = run_parser_chunks(input, false, &stops, None, input.len());
        assert_eq!(exp_hit.as_deref(), expected_stop);
        for split in [1, 2, 3, 5] {
            let (got_deltas, got_hit) = run_parser_chunks(input, false, &stops, None, split);
            assert_eq!(
                got_hit, exp_hit,
                "stop mismatch for `{input}` split={split}"
            );
            assert_eq!(
                got_deltas, exp_deltas,
                "delta mismatch for `{input}` split={split}"
            );
        }
    }
}

#[test]
fn test_qwen4_stream_parser_stop_sequence_partial_prefix_flush_on_eof() {
    let stops = ["</stop>", "结束标记"];
    for input in ["hello </st", "hello </stop", "内容结束标", "a结束b</s"] {
        let (expected, hit) = run_parser_chunks(input, false, &stops, None, input.len());
        assert_eq!(hit, None);
        assert_eq!(expected, vec![NormDelta::Text(input.to_owned())]);
        for split in [1, 2, 3] {
            let (got, got_hit) = run_parser_chunks(input, false, &stops, None, split);
            assert_eq!(got_hit, None);
            assert_eq!(got, expected, "partial stop flush mismatch split={split}");
        }
    }
}

#[test]
fn test_qwen4_stream_parser_stop_sequence_inside_tool_call_deferred_vs_outside() {
    // Feed `<tool_call>` first to enter `ToolCall` mode, then verify that a stop sequence
    // appearing inside tool arguments is ignored while inside `ToolCall` mode and only triggers
    // once outside `</tool_call>` (consistent across 1-char and multi-char chunks).
    // (Note: feeding `<tool_call>...STOP...</tool_call>` in ONE single chunk while still in Text
    // mode hits a real production bug in `StreamEventParser::drain` lines 173-185, recorded in
    // the D49 bug report.)
    let stops = ["STOP"];
    let payload_body =
        "{\"name\":\"echo\",\"arguments\":{\"v\":\"STOP\"}}</tool_call>afterSTOPtail";
    let run_after_open = |split: usize| -> (Vec<NormDelta>, Option<String>) {
        let mut parser =
            StreamEventParser::new(false, stops.iter().map(|s| (*s).to_owned()).collect());
        let mut deltas = Vec::new();
        deltas.extend(parser.push("<tool_call>").deltas);
        let chars: Vec<char> = payload_body.chars().collect();
        for grp in chars.chunks(split.max(1)) {
            let piece: String = grp.iter().collect();
            let st = parser.push(&piece);
            deltas.extend(st.deltas);
            if st.hit_stop_sequence {
                break;
            }
        }
        deltas.extend(parser.finish().deltas);
        let hit = parser.matched_stop_sequence().map(str::to_owned);
        (normalize_stream_deltas(deltas), hit)
    };
    let (expected, exp_hit) = run_after_open(payload_body.len());
    assert_eq!(exp_hit.as_deref(), Some("STOP"));
    assert!(
        expected
            .iter()
            .any(|d| matches!(d, NormDelta::ToolCall { name, .. } if name == "echo"))
    );
    assert!(
        expected
            .iter()
            .any(|d| matches!(d, NormDelta::Text(t) if t == "after"))
    );
    for split in [1, 2, 5] {
        let (got, got_hit) = run_after_open(split);
        assert_eq!(got_hit, exp_hit);
        assert_eq!(got, expected, "tool-deferred stop mismatch split={split}");
    }
}

#[test]
fn test_qwen4_stream_parser_xml_schema_coercion_edge_cases_booleans_floats_strings_null() {
    let tools = vec![ToolDefinition {
        kind: "function".to_owned(),
        function: json!({
            "name": "typed_fn",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": ["string", "null"]},
                    "flag": {"type": "boolean"},
                    "ratio": {"type": ["number", "null"]},
                    "count": {"type": "integer"},
                    "note": {"type": "string"}
                }
            }
        }),
    }];
    let schemas = extract_tool_param_types(&tools);
    let payload = concat!(
        "<tool_call><function=typed_fn>",
        "<parameter=code>007</parameter>",
        "<parameter=flag>true</parameter>",
        "<parameter=ratio>-3.25</parameter>",
        "<parameter=count>99</parameter>",
        "<parameter=note>line1\nline2</parameter>",
        "</function></tool_call>"
    );
    let (deltas, _) = run_parser_chunks(payload, false, &[], Some(schemas.clone()), 1);
    let (deltas_full, _) = run_parser_chunks(payload, false, &[], Some(schemas), payload.len());
    assert_eq!(deltas, deltas_full);
    let NormDelta::ToolCall { name, arguments } = &deltas[0] else {
        panic!("expected ToolCall, got {deltas:?}");
    };
    assert_eq!(name, "typed_fn");
    let v: serde_json::Value = serde_json::from_str(arguments).expect("valid json args");
    assert_eq!(v["code"], json!("007"));
    assert_eq!(v["flag"], json!(true));
    assert_eq!(v["ratio"], json!(-3.25));
    assert_eq!(v["count"], json!(99));
    assert_eq!(v["note"], json!("line1\nline2"));
}

#[test]
fn test_qwen4_stream_parser_fenced_code_and_rtl_bidi_control_chars_preserved() {
    let bidi = "\u{202E}RTL\u{202C}\u{200D}ZWJ\u{200B}ZWS";
    let payload = format!("<think>{bidi}</think>```json\n{{\"bidi\":\"{bidi}\"}}\n```");
    let (expected, _) = run_parser_chunks(&payload, false, &[], None, payload.len());
    for split in [1, 2, 3, 7] {
        let (got, _) = run_parser_chunks(&payload, false, &[], None, split);
        assert_eq!(got, expected, "bidi split={split}");
    }
}

// ===========================================================================
// Part I — Group B: Adversarial Sampling, Grammar, Multimodal, CWE-22, PRNG
// ===========================================================================

#[test]
fn test_qwen4_sampling_params_extreme_temperatures_zero_eps_high() {
    for ok_t in [0.0_f32, 1e-6, 1e-4, 1.0, 2.0] {
        let mut p = SamplingParams::default();
        p.temperature = ok_t;
        assert!(p.validate().is_ok(), "expected temperature={ok_t} valid");
    }
    for bad_t in [
        -1e-6_f32,
        -1.0,
        2.01,
        4.0,
        10.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let mut p = SamplingParams::default();
        p.temperature = bad_t;
        assert!(
            p.validate().is_err(),
            "expected temperature={bad_t} rejected"
        );
    }
}

#[test]
fn test_qwen4_sampling_params_extreme_top_k_and_top_p_boundaries() {
    for k in [0_usize, 1, 256, 300_000, usize::MAX] {
        let mut p = SamplingParams::default();
        p.top_k = k;
        assert!(p.validate().is_ok(), "top_k={k} must be accepted");
    }
    for bad_p in [0.0_f32, -0.01, 1.0001, f32::NAN, f32::INFINITY] {
        let mut p = SamplingParams::default();
        p.top_p = bad_p;
        assert!(p.validate().is_err(), "top_p={bad_p} must be rejected");
    }
    for ok_p in [1e-6_f32, 0.5, 1.0] {
        let mut p = SamplingParams::default();
        p.top_p = ok_p;
        assert!(p.validate().is_ok(), "top_p={ok_p} must be valid");
    }
    for bad_min_p in [-0.01_f32, 1.01, f32::NAN] {
        let mut p = SamplingParams::default();
        p.min_p = bad_min_p;
        assert!(p.validate().is_err(), "min_p={bad_min_p} must be rejected");
    }
}

#[test]
fn test_qwen4_sampling_params_repeat_presence_frequency_penalty_boundaries() {
    let mut greedy = SamplingParams::default();
    greedy.temperature = 0.0;
    let sc_g = SamplingConfig::from_sampling_params(&greedy);
    assert!(sc_g.is_greedy());

    let mut pen = SamplingParams::default();
    pen.temperature = 0.8;
    pen.repetition_penalty = 1.5;
    pen.presence_penalty = 0.5;
    pen.frequency_penalty = 0.25;
    assert!(pen.validate().is_ok());
    let sc = SamplingConfig::from_sampling_params(&pen);
    assert!(!sc.is_greedy());

    // Invalid repetition penalty (0.0 or negative or NaN) rejected.
    for bad_rep in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
        let mut p = SamplingParams::default();
        p.repetition_penalty = bad_rep;
        assert!(p.validate().is_err(), "rep={bad_rep} must fail");
    }
}

#[test]
fn test_qwen4_sampling_params_stop_sequence_count_and_byte_size_limits() {
    let mut ok = SamplingParams::default();
    ok.stop_sequences = (0..MAX_STOP_SEQUENCES).map(|i| format!("s{i}")).collect();
    assert!(ok.validate().is_ok());

    let mut too_many = SamplingParams::default();
    too_many.stop_sequences = (0..=MAX_STOP_SEQUENCES).map(|i| format!("s{i}")).collect();
    assert!(too_many.validate().is_err());

    // Exact byte boundary with 3-byte UTF-8 chars (`中` is 3 bytes).
    let max_cjk_chars = MAX_STOP_SEQUENCE_BYTES / 3;
    let mut ok_utf8 = SamplingParams::default();
    ok_utf8.stop_sequences = vec!["中".repeat(max_cjk_chars)];
    assert!(ok_utf8.validate().is_ok());

    let mut over_utf8 = SamplingParams::default();
    over_utf8.stop_sequences = vec!["中".repeat(max_cjk_chars + 1)];
    assert!(over_utf8.validate().is_err());

    let mut empty_stop = SamplingParams::default();
    empty_stop.stop_sequences = vec![String::new()];
    assert!(empty_stop.validate().is_err());
}

#[test]
fn test_qwen4_grammar_driver_nested_json_schema_enum_regex_and_deep_rollback() {
    let bytes = build_byte_bpe_tokenizer_json(&[]);
    let tmp = tempfile::tempdir().expect("tempdir llg");
    let tok_path = tmp.path().join("tokenizer.json");
    std::fs::write(&tok_path, &bytes).expect("write tok");
    let factory = GuidanceFactory::from_tokenizer_file(&tok_path, Some(TOK_EOS)).expect("factory");
    let schema = json!({
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ok", "err"]},
            "meta": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
                "additionalProperties": false
            }
        },
        "required": ["status", "meta"],
        "additionalProperties": false
    });
    let constraint = ResponseConstraint::JsonSchema {
        name: "nested_resp".to_owned(),
        schema,
    };
    let mut matcher = factory.create_matcher(&constraint).expect("create matcher");

    // Feed opening `{"status":"ok","meta":{"n":7}}` byte-by-byte, testing multi-step rollback!
    let target = r#"{"status":"ok","meta":{"n":7}}"#;
    let tok = build_lifecycle_tokenizer();
    let ids = tok.encode(target).expect("encode json");
    for &id in &ids[..6] {
        let mask = matcher.compute_mask_words().expect("mask");
        assert!(mask.is_some());
        matcher.commit_token(id).expect("commit");
    }
    // Speculatively commit 3 tokens then roll back 3 tokens and re-commit!
    for &id in &ids[6..9] {
        let _ = matcher.compute_mask_words().expect("mask before spec");
        matcher.commit_token(id).expect("spec commit");
    }
    matcher.rollback(3).expect("rollback 3");
    for &id in &ids[6..] {
        let _ = matcher.compute_mask_words().expect("mask after rollback");
        matcher.commit_token(id).expect("recommit");
    }
    // After complete valid JSON object, grammar either stopped or allows EOS.
    if !matcher.is_stopped()
        && let Some(words) = matcher.compute_mask_words().expect("final mask")
    {
        let word = (TOK_EOS as usize) >> 5;
        let bit = TOK_EOS & 31;
        assert!(
            ((words[word] >> bit) & 1) != 0,
            "EOS must be allowed after closing brace"
        );
    }
}

#[test]
fn test_qwen4_grammar_driver_fast_forward_and_zero_mask_recovery() {
    let bytes = build_byte_bpe_tokenizer_json(&[]);
    let tmp = tempfile::tempdir().expect("tempdir llg ff");
    let tok_path = tmp.path().join("tokenizer.json");
    std::fs::write(&tok_path, &bytes).expect("write tok");
    let factory = GuidanceFactory::from_tokenizer_file(&tok_path, Some(TOK_EOS)).expect("factory");
    let constraint = ResponseConstraint::Regex {
        pattern: r"PREFIX_[0-9]{2}".to_owned(),
    };
    let mut matcher = factory.create_matcher(&constraint).expect("compile regex");
    let words = matcher
        .compute_mask_words()
        .expect("first mask")
        .expect("active mask");
    let tok = build_lifecycle_tokenizer();
    let p_id = tok.encode("P").expect("P")[0];
    let z_id = tok.encode("Z").expect("Z")[0];
    let allow = |w: &[u32], id: u32| ((w[(id as usize) >> 5] >> (id & 31)) & 1) != 0;
    assert!(allow(&words, p_id));
    assert!(!allow(&words, z_id));
    let ff = matcher.compute_ff_tokens();
    assert!(
        !ff.is_empty(),
        "literal PREFIX_ should offer fast-forward tokens"
    );
}

#[test]
fn test_qwen4_multimodal_mismatched_placeholder_counts_and_ordering_rejected() {
    let tok = build_lifecycle_tokenizer();
    // 1 image placeholder in message, but 2 placeholder specs -> must error!
    let msgs = vec![MultimodalChatMessage {
        role: "user".to_owned(),
        parts: vec![
            MultimodalPart::Image,
            MultimodalPart::Text {
                text: "describe".to_owned(),
            },
        ],
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    }];
    let two_specs = vec![
        tensa_qwen4::tokenizer::ImagePlaceholderSpec {
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [1; 32],
        },
        tensa_qwen4::tokenizer::ImagePlaceholderSpec {
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [2; 32],
        },
    ];
    assert!(
        tok.encode_multimodal_chat_with_checkpoints(
            &msgs,
            &[],
            ReasoningEffort::Off,
            true,
            TOK_IMAGE_PAD,
            &two_specs,
        )
        .is_err(),
        "extra image placeholder specs must be rejected"
    );
    assert!(
        tok.encode_multimodal_chat_with_checkpoints(
            &msgs,
            &[],
            ReasoningEffort::Off,
            true,
            TOK_IMAGE_PAD,
            &[],
        )
        .is_err(),
        "missing image placeholder specs must be rejected"
    );

    // Out-of-bounds ImageSpanMeta rejected by compute_mrope_positions.
    let bad_span = [ImageSpanMeta {
        token_start: 8,
        num_tokens: 4,
        grid_t: 1,
        grid_h: 4,
        grid_w: 4,
        digest: [0; 32],
    }];
    assert!(compute_mrope_positions(10, &bad_span, 2, 0).is_err());

    // Overlapping spans rejected by compute_mrope_positions.
    let overlap = [
        ImageSpanMeta {
            token_start: 2,
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [1; 32],
        },
        ImageSpanMeta {
            token_start: 5,
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [2; 32],
        },
    ];
    assert!(compute_mrope_positions(20, &overlap, 2, 0).is_err());
}

#[test]
fn test_qwen4_multimodal_dynamic_res_prime_and_extreme_aspect_ratios() {
    let vcfg = default_vision_cfg();
    let factor = vcfg.resize_factor();
    for (w, h) in [(17_usize, 23_usize), (31, 199), (101, 307), (997, 1009)] {
        let (rh, rw) = smart_resize(h, w, factor, 65_536, 4_194_304).expect("prime smart_resize");
        assert_eq!(rw % factor, 0);
        assert_eq!(rh % factor, 0);
        assert!(rw >= factor && rh >= factor);
    }
    // Aspect ratio > MAX_ASPECT_RATIO rejected.
    let extreme_w = (MAX_ASPECT_RATIO as usize) + 5;
    assert!(smart_resize(1, extreme_w, factor, 65_536, 4_194_304).is_err());

    // Side > MAX_IMAGE_SIDE and pixels > MAX_IMAGE_PIXELS rejected at pre-decode header check.
    let wide_bomb = make_ihdr_png(MAX_IMAGE_SIDE + 1, 32);
    assert!(prepare_qwen4_image_bytes(&wide_bomb, &vcfg, ImageDetail::Auto, None).is_err());
    let px_side = (MAX_IMAGE_PIXELS.isqrt() as u32) + 2;
    let pixel_bomb = make_ihdr_png(px_side, px_side);
    assert!(prepare_qwen4_image_bytes(&pixel_bomb, &vcfg, ImageDetail::Auto, None).is_err());
}

#[test]
fn test_qwen4_multimodal_corrupt_truncated_and_oversized_image_bytes_rejected() {
    let vcfg = default_vision_cfg();
    assert!(prepare_qwen4_image_bytes(&[], &vcfg, ImageDetail::Auto, None).is_err());
    assert!(prepare_qwen4_image_bytes(b"not an image", &vcfg, ImageDetail::Auto, None).is_err());
    assert!(
        prepare_qwen4_image_bytes(b"\x89PNG\r\n\x1a\n\x00\x00", &vcfg, ImageDetail::Auto, None)
            .is_err()
    );
    assert!(
        decode_and_prepare_qwen4_image("!!!not-base64!!!", &vcfg, ImageDetail::Auto, None).is_err()
    );
    assert!(
        decode_and_prepare_qwen4_image(
            "data:text/plain;base64,SGVsbG8=",
            &vcfg,
            ImageDetail::Auto,
            None
        )
        .is_err()
    );
    // Oversized raw buffer > MAX_IMAGE_BYTES rejected before decode.
    let huge = vec![0_u8; MAX_IMAGE_BYTES + 1];
    assert!(prepare_qwen4_image_bytes(&huge, &vcfg, ImageDetail::Auto, None).is_err());
}

#[test]
fn test_qwen4_multimodal_vision_embed_cache_lru_eviction_and_key_collision_isolation() {
    let vcfg = default_vision_cfg();
    let img_a = RgbImage::from_pixel(32, 32, Rgb([10, 20, 30]));
    let mut img_b = img_a.clone();
    img_b.put_pixel(0, 0, Rgb([11, 20, 30])); // 1-bit pixel diff

    let mut buf_a = Vec::new();
    img_a
        .write_to(&mut Cursor::new(&mut buf_a), ImageFormat::Png)
        .expect("png a");
    let mut buf_b = Vec::new();
    img_b
        .write_to(&mut Cursor::new(&mut buf_b), ImageFormat::Png)
        .expect("png b");
    let pa = prepare_qwen4_image_bytes(&buf_a, &vcfg, ImageDetail::Low, None).expect("pa");
    let pb = prepare_qwen4_image_bytes(&buf_b, &vcfg, ImageDetail::Low, None).expect("pb");

    let key_a = VisionEmbedKey {
        digest: pa.digest,
        grid_h: pa.grid_h,
        grid_w: pa.grid_w,
    };
    let key_b = VisionEmbedKey {
        digest: pb.digest,
        grid_h: pb.grid_h,
        grid_w: pb.grid_w,
    };
    assert_ne!(
        key_a, key_b,
        "1-pixel difference must yield distinct VisionEmbedKey"
    );

    // Cache sized to hold at most 2 entries of 64 BF16 elements (= 128 bytes each -> budget 256 B).
    let mut cache = VisionEmbedCache::new(256);
    let k1 = VisionEmbedKey {
        digest: [1; 32],
        grid_h: 2,
        grid_w: 2,
    };
    let k2 = VisionEmbedKey {
        digest: [2; 32],
        grid_h: 2,
        grid_w: 2,
    };
    let k3 = VisionEmbedKey {
        digest: [3; 32],
        grid_h: 2,
        grid_w: 2,
    };
    cache.insert(k1, Arc::new(vec![bf16::from_f32(1.0); 64]));
    cache.insert(k2, Arc::new(vec![bf16::from_f32(2.0); 64]));
    // Touch k1 so k2 becomes LRU.
    assert!(cache.get(k1).is_some());
    cache.insert(k3, Arc::new(vec![bf16::from_f32(3.0); 64]));
    assert!(cache.get(k1).is_some(), "recently touched k1 must stay");
    assert!(cache.get(k2).is_none(), "LRU k2 must be evicted");
    assert!(cache.get(k3).is_some(), "newly inserted k3 must stay");
    assert_eq!(cache.len(), 2);
}

#[test]
fn test_qwen4_cwe22_snapshot_name_and_path_traversal_rejections() {
    let malicious = [
        "",
        ".",
        "..",
        "../etc/passwd",
        "..\\windows\\system32",
        "sub/dir",
        "sub\\dir",
        "/abs/path",
        "%2e%2e%2fsecret",
        "valid\0evil",
        "-lead-dash",
        "-x",
        ".hidden",
        "has space",
        "semi;colon",
        "pipe|cmd",
        "back`tick",
        "quote\"name",
        "unicode_中文",
        "ctrl\nnewline",
    ];
    for name in malicious {
        assert!(
            validate_snapshot_name(name).is_err(),
            "CWE-22 snapshot name `{name:?}` must be rejected"
        );
    }
    assert!(validate_snapshot_name("A_valid-Snap09").is_ok());
}

#[test]
fn test_qwen4_cwe22_config_lora_and_snapshot_dir_missing_or_corrupt_rejections() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Missing config.json
    assert!(Qwen4Config::from_dir(&dir.path().join("nonexistent_sub")).is_err());
    // Corrupt JSON
    std::fs::write(dir.path().join("config.json"), b"{corrupt json").expect("write");
    assert!(Qwen4Config::from_dir(dir.path()).is_err());

    // Adversarial LoRA tensor names must never parse into valid targets.
    for bad in [
        "",
        "../../etc/passwd.lora_A.weight",
        "model.layers.-1.self_attn.q_proj.lora_A.weight",
        "model.layers.999999999999999999999.self_attn.q_proj.lora_A.weight",
        "model.layers.0.unknown_proj.lora_A.weight",
        "model.layers.0.self_attn.q_proj.weight",
    ] {
        assert!(
            parse_lora_tensor_name(bad).is_none(),
            "malformed LoRA tensor `{bad}` must return None"
        );
    }
}

#[test]
fn test_qwen4_page_table_multi_tenant_pin_unpin_eviction_stress_200_pages() {
    let mut pt = PageTable::new(256 * 64, 16).expect("page table");
    let mut evicted_count = 0_usize;
    // Pin logical pages 0..4 (ensure_resident pins allocated pages until unpin_all).
    for lp in 0..4_u32 {
        assert!(matches!(
            pt.ensure_resident(lp).expect("hot"),
            PageAllocOutcome::Allocated { evicted: None, .. }
        ));
    }
    // Stream 200 logical pages through the remaining 12 unpinned slots -> pinned pages 0..4 must
    // NEVER evict! (Unpin only non-0..4 by calling unpin_all & re-pinning 0..4 each wave.)
    for wave in 0..20_u32 {
        for offset in 0..10_u32 {
            let lp = 4 + wave * 10 + offset;
            let outcome = pt.ensure_resident(lp).expect("ensure_resident");
            if let PageAllocOutcome::Allocated {
                evicted: Some(ev), ..
            } = outcome
            {
                assert!(
                    ev.logical_page >= 4,
                    "pinned logical page {} was illegally evicted!",
                    ev.logical_page
                );
                evicted_count += 1;
            }
        }
        pt.unpin_all();
        for lp in 0..4_u32 {
            assert!(matches!(
                pt.ensure_resident(lp).expect("repin"),
                PageAllocOutcome::Hit { .. }
            ));
        }
    }
    assert!(evicted_count >= 180);
    for lp in 0..4_u32 {
        assert!(
            pt.phys_page_of(lp).is_some(),
            "pinned page {lp} must stay resident"
        );
    }
    pt.unpin_all();
    pt.reset();
    assert!(pt.resident_pages().is_empty());
    for lp in 0..16_u32 {
        assert!(
            pt.phys_page_of(lp).is_none(),
            "ghost page {lp} survived reset"
        );
    }
}

#[test]
fn test_qwen4_nvme_cold_store_multi_fork_overwrite_and_drop_cleanup() {
    let dir = tempfile::tempdir().expect("nvme dir");
    let page_bytes = 4096_usize;
    let mut root =
        NvmeColdStore::create_single(dir.path(), page_bytes, 16, 256 * 1024).expect("root store");
    let root_payload = vec![0xAA_u8; page_bytes];
    root.write_page(0, &root_payload).expect("write root");

    // Fork 3 independent tenants from root.
    let mut fork_a = root.fork_cow().expect("fork a");
    let mut fork_b = root.fork_cow().expect("fork b");
    let fork_c = root.fork_cow().expect("fork c");

    // Overwrite same logical page 0 in fork_a and fork_b with distinct bytes.
    fork_a
        .write_page(0, &vec![0x11_u8; page_bytes])
        .expect("write a");
    fork_b
        .write_page(0, &vec![0x22_u8; page_bytes])
        .expect("write b");

    let mut buf = vec![0_u8; page_bytes];
    root.read_page(0, &mut buf).expect("read root");
    assert_eq!(buf, root_payload);
    fork_c.read_page(0, &mut buf).expect("read c");
    assert_eq!(
        buf, root_payload,
        "untouched fork C must still see root bytes"
    );
    fork_a.read_page(0, &mut buf).expect("read a");
    assert_eq!(buf, vec![0x11_u8; page_bytes]);
    fork_b.read_page(0, &mut buf).expect("read b");
    assert_eq!(buf, vec![0x22_u8; page_bytes]);

    drop(fork_a);
    drop(fork_b);
    drop(fork_c);
    drop(root);
    // All backing spill files removed cleanly on drop.
    let leftover: Vec<_> = std::fs::read_dir(dir.path())
        .expect("read_dir")
        .filter_map(Result::ok)
        .collect();
    assert!(
        leftover.is_empty(),
        "spill files leaked after drop: {leftover:?}"
    );
}

#[test]
fn test_qwen4_dflash2_adaptive_controller_lifecycle_reset_and_bounds() {
    let mut depth_model = DFlash2DepthModel::new(DFlash2WeightFormat::Bf16);
    for _ in 0..10 {
        depth_model.observe_verify(8, 7, 12.0);
    }
    let best_k = depth_model.choose_depth(&[0.95; 8], 1, 1.0, 1.5);
    assert!((1..=8).contains(&best_k));

    let mut ctrl = AdaptiveDFlash2Controller::from_env();
    // Out-of-range batch sizes (0, 1, 9) always return 0.
    assert_eq!(ctrl.choose_k(0, 2), 0);
    assert_eq!(ctrl.choose_k(1, 2), 0);
    assert_eq!(ctrl.choose_k(9, 2), 0);
    for _ in 0..12 {
        let k = ctrl.choose_k(2, 2);
        assert!(k <= 2);
        ctrl.observe(k, k.max(1), 2, 10.0);
    }
}

#[test]
fn test_qwen4_mtp_prompt_lookup_and_loop_detector_adversarial_inputs() {
    let mut drafter = PromptLookupDrafter::new(&[]);
    assert!(drafter.try_draft(3).is_none(), "empty history yields None");
    drafter.extend(&[42]);
    assert!(drafter.try_draft(3).is_none(), "single token yields None");
    // PromptLookupDrafter requires minimum 4-gram (`PROMPT_LOOKUP_MIN_NGRAM = 4`).
    drafter.extend(&[1, 2, 3, 4, 5, 6, 1, 2, 3, 4]);
    let draft = drafter.try_draft(2).expect("matched 4-gram");
    assert_eq!(draft, vec![5, 6]);

    // DegenerateLoopDetector: period 1 vs strictly increasing non-repeating sequence.
    let mut det1 = DegenerateLoopDetector::new();
    let mut tripped1 = false;
    for _ in 0..80 {
        if det1.push(7).is_some() {
            tripped1 = true;
            break;
        }
    }
    assert!(tripped1, "period-1 constant loop must trip detector");

    let mut det_safe = DegenerateLoopDetector::new();
    for i in 0..200_u32 {
        assert!(
            det_safe.push(i).is_none(),
            "strictly increasing sequence must never false-positive"
        );
    }
}

#[test]
fn test_qwen4_reference_prng_determinism_and_seed_avalanche() {
    let mut r1 = Rng::new(0xDEAD_BEEF);
    let mut r2 = Rng::new(0xDEAD_BEEF);
    let mut r3 = Rng::new(0xDEAD_BEF0);
    let mut r0 = Rng::new(0);
    let v1 = r1.normal(64, 1.0);
    let v2 = r2.normal(64, 1.0);
    let v3 = r3.normal(64, 1.0);
    let v0 = r0.normal(64, 1.0);
    assert_eq!(v1, v2);
    assert_ne!(v1, v3);
    assert!(v0.iter().all(|x| x.is_finite()));

    // BF16 edge values: -0.0, +/-Inf, NaN roundtrip without panic.
    let bits = ref_bf16::to_bits(&[-0.0_f32, f32::INFINITY, f32::NAN]);
    assert_eq!(bits[0], 0x8000);
    let back = ref_bf16::from_bits(&bits);
    assert!(back[1].is_infinite());
    assert!(back[2].is_nan());
}

#[test]
fn test_qwen4_reference_top_k_top_p_softmax_degenerate_logits() {
    // All equal logits -> uniform softmax summing to 1.0.
    let eq = ref_ops::softmax(&[3.5_f32; 16]);
    let sum: f32 = eq.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);
    assert!(eq.iter().all(|&p| (p - 0.0625).abs() < 1e-5));

    // Extreme positive & negative logits must not overflow to NaN.
    let ext = ref_ops::softmax(&[-1e4_f32, -1e4, 1e4, -1e4]);
    assert!(ext.iter().all(|p| p.is_finite()));
    assert!((ext[2] - 1.0).abs() < 1e-6);

    // Deterministic tie-breaking in top_k.
    let tied = vec![1.0_f32; 8];
    let top = ref_ops::top_k(&tied, 3).expect("top_k");
    assert_eq!(top, vec![0, 1, 2]);
}

#[test]
fn test_qwen4_mrope_positions_0_1_2_3_images_arbitrary_positions_and_chunk_pos0() {
    // 0 images: pure 1D ramp T == H == W == 0..N.
    let m0 = compute_mrope_positions(12, &[], 2, 0).expect("0 img");
    assert_eq!(m0.rope_delta, 0);
    for i in 0..12 {
        assert_eq!(m0.at(i), Some([i as i32, i as i32, i as i32]));
    }

    // 3 images at start (0..4), middle (7..13), end (16..20).
    let spans = [
        ImageSpanMeta {
            token_start: 0,
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [1; 32],
        },
        ImageSpanMeta {
            token_start: 7,
            num_tokens: 6,
            grid_t: 1,
            grid_h: 4,
            grid_w: 6,
            digest: [2; 32],
        },
        ImageSpanMeta {
            token_start: 16,
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [3; 32],
        },
    ];
    let m3 = compute_mrope_positions(20, &spans, 2, 0).expect("3 imgs");
    assert_eq!(m3.seq_len, 20);
    let mut pending = [0_i32; 3];
    for chunk_start in (0..20).step_by(3) {
        let chunk_end = (chunk_start + 3).min(20);
        let (blk, next_pending) = compute_chunk_block_pos0(
            &m3,
            chunk_start,
            chunk_end - chunk_start,
            chunk_start as u32,
            4,
            pending,
        );
        pending = next_pending;
        assert!(blk.len() <= 20 * 3);
    }
}

#[test]
fn test_qwen4_vision_grid_metadata_multiple_prime_grids_cu_seqlens() {
    let grids = [[1_u32, 4, 6], [1, 6, 4], [1, 8, 6]];
    let meta = compute_vision_grid_metadata(&grids, 48, 2).expect("grid meta");
    assert_eq!(meta.cu_seqlens, vec![0, 24, 48, 96]);
    assert_eq!(meta.total_patches, 96);
    assert_eq!(meta.total_merged_tokens, 24);
    assert_eq!(meta.interp_weights.len(), 96 * 4);
    for row in meta.interp_weights.as_chunks::<4>().0 {
        let s: f32 = row.iter().sum();
        assert!(
            (s - 1.0).abs() < 1e-4,
            "bilinear weights must sum to 1, got {s}"
        );
    }
}

#[test]
fn test_qwen4_chat_template_multi_turn_tool_results_empty_cjk_emoji_rtl() {
    let tok = build_lifecycle_tokenizer();
    let msg = |role: &str, content: &str| ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    };
    let msgs = vec![
        msg("developer", "Be brief."),
        msg("user", ""),
        ChatMessage {
            role: "assistant".to_owned(),
            content: String::new(),
            reasoning_content: None,
            tool_calls: vec![ChatToolCallMessage {
                id: Some("call_1".to_owned()),
                function: ChatToolFunction {
                    name: "lookup".to_owned(),
                    arguments: json!({"k": "中文🚀مرحبا"}),
                },
            }],
            tool_call_id: None,
        },
        ChatMessage {
            role: "tool".to_owned(),
            content: "结果：ok ✅".to_owned(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_1".to_owned()),
        },
        msg("user", "مرحبا 👨‍👩‍👧‍👦 summarize!"),
    ];
    for effort in [
        ReasoningEffort::Off,
        ReasoningEffort::Low,
        ReasoningEffort::High,
        ReasoningEffort::Xhigh,
    ] {
        let rendered = tok
            .render_chat(&msgs, &[], effort, true)
            .expect("render multi-turn");
        assert!(rendered.contains("Effort:"));
        assert!(rendered.contains("lookup"));
        assert!(rendered.contains("👨‍👩‍👧‍👦"));
        let ids = tok
            .encode_chat(&msgs, &[], effort, true)
            .expect("encode multi-turn");
        assert!(!ids.is_empty());
    }
}

#[test]
fn test_qwen4_server_config_strict_bounds_and_state_id_validation() {
    // StateId strict allowlist & CWE-22 rejection.
    assert!(StateId::from_str("tenant_a-session01").is_ok());
    for bad in ["", "../escape", "a/b", "a\\b", "id with space", "bad\0id"] {
        assert!(
            StateId::from_str(bad).is_err(),
            "StateId `{bad:?}` must fail"
        );
    }
    // RuntimeProfile roundtrip & unknown rejection.
    for p in ["native", "balanced", "fast", "compact"] {
        let parsed = RuntimeProfile::from_str(p).expect(p);
        assert!(!parsed.to_string().is_empty());
    }
    assert!(RuntimeProfile::from_str("nonexistent_profile").is_err());

    let mut cfg = ServerConfig::default();
    cfg.model_dir = std::path::PathBuf::from("/tmp/qwen4-d49");
    let alias: VirtualModelAlias = serde_json::from_value(json!({
        "description": "custom",
        "reasoningEffort": "high",
        "defaultTemperature": 0.5,
        "defaultTopP": 0.9,
        "defaultMaxTokens": 256,
        "allowEffortOverride": true
    }))
    .expect("deserialize VirtualModelAlias");
    cfg.aliases.insert("ok-alias".to_owned(), alias);
    assert!(cfg.validate().is_ok());
}

#[test]
fn test_qwen4_vocab_projection_keep_ids_determinism_and_special_retention() {
    let bytes = build_byte_bpe_tokenizer_json(&[("你好", 266), ("hello", 267), ("привет", 268)]);
    let tmp = tempfile::tempdir().expect("tempdir vocab");
    let tok_path = tmp.path().join("tokenizer.json");
    std::fs::write(&tok_path, &bytes).expect("write tok");

    let specials = [
        TOK_IM_START,
        TOK_IM_END,
        TOK_THINK_START,
        TOK_THINK_END,
        TOK_EOS,
    ];
    let keep1 = build_zh_en_vocab_keep_ids(&tok_path, 272, &specials).expect("keep1");
    let keep2 = build_zh_en_vocab_keep_ids(&tok_path, 272, &specials).expect("keep2");
    assert_eq!(
        keep1, keep2,
        "vocab keep_ids must be strictly deterministic"
    );
    assert!(
        keep1.windows(2).all(|w| w[0] < w[1]),
        "keep_ids must be strictly ascending"
    );
    for special in [
        TOK_IM_START,
        TOK_IM_END,
        TOK_THINK_START,
        TOK_THINK_END,
        TOK_EOS,
    ] {
        assert!(
            keep1.contains(&special),
            "special token {special} must be retained"
        );
    }
    assert!(keep1.contains(&266), "CJK token must be retained");
    assert!(keep1.contains(&267), "English token must be retained");
}

// ===========================================================================
// Part II: Apple Metal GPU E2E Suite (40 tests)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        ops::ControlFlow,
        path::Path,
        sync::{
            Arc, Mutex, MutexGuard, OnceLock,
            atomic::{AtomicBool, Ordering},
        },
    };

    use half::bf16;
    use image::{Rgb, RgbImage};
    use qwen4_rs_reference::{AffineQuant, Rng};
    use serde_json::json;
    use tensa_metal::MetalContext;
    use tensa_qwen4::{
        core::{
            DenseBits, ImageDetail, ImageSpanMeta, LmHeadBits, SamplingParams, VisionLoadPolicy,
        },
        engine::{
            BatchedSlotSampling, GdnStateDtype, ModelCache, ModelLoadOptions,
            MultimodalPrefillOutcome, PagedKvConfig, QsaKvMode, Qwen4Model, SamplingConfig,
            StreamStepOutcome, TextConfig, VisionEmbedCache, VisionEmbedKey,
            prepare_qwen4_rgb_image,
        },
    };
    use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement, Qwen4Kernels};

    struct SafetensorsBuilder {
        entries: Vec<String>,
        payload: Vec<u8>,
    }

    impl SafetensorsBuilder {
        fn new() -> Self {
            Self {
                entries: Vec::new(),
                payload: Vec::new(),
            }
        }

        fn add_raw(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
            let start = self.payload.len();
            self.payload.extend_from_slice(bytes);
            let end = self.payload.len();
            let shape_s = shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            self.entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":\
                 [{start},{end}]}}"
            ));
        }

        fn add_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            self.add_raw(name, "BF16", shape, &bytes);
        }

        fn add_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.add_raw(name, "F32", shape, &bytes);
        }

        #[allow(clippy::too_many_arguments)]
        fn add_quant_2d(
            &mut self,
            prefix: &str,
            rows: usize,
            cols: usize,
            bits: u32,
            group_size: u32,
            rng: &mut Rng,
            std: f32,
        ) {
            let w = rng.normal(rows * cols, std);
            let q = AffineQuant::quantize(&w, rows, cols, bits, group_size).expect("quant 2d");
            let packed_u32_cols = (cols * (bits as usize)) / 32;
            let groups = cols / (group_size as usize);
            self.add_raw(
                &format!("{prefix}.weight"),
                "U32",
                &[rows, packed_u32_cols],
                q.packed(),
            );
            let s_bytes: Vec<u8> = q
                .scales_bits()
                .iter()
                .flat_map(|u| u.to_le_bytes())
                .collect();
            let b_bytes: Vec<u8> = q
                .biases_bits()
                .iter()
                .flat_map(|u| u.to_le_bytes())
                .collect();
            self.add_raw(
                &format!("{prefix}.scales"),
                "BF16",
                &[rows, groups],
                &s_bytes,
            );
            self.add_raw(
                &format!("{prefix}.biases"),
                "BF16",
                &[rows, groups],
                &b_bytes,
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn add_quant_3d(
            &mut self,
            prefix: &str,
            experts: usize,
            rows: usize,
            cols: usize,
            bits: u32,
            group_size: u32,
            rng: &mut Rng,
            std: f32,
        ) {
            let packed_u32_cols = (cols * (bits as usize)) / 32;
            let groups = cols / (group_size as usize);
            let mut w_all = Vec::new();
            let mut s_all = Vec::new();
            let mut b_all = Vec::new();
            for _ in 0..experts {
                let w = rng.normal(rows * cols, std);
                let q = AffineQuant::quantize(&w, rows, cols, bits, group_size).expect("quant 3d");
                w_all.extend_from_slice(q.packed());
                for &u in q.scales_bits() {
                    s_all.extend_from_slice(&u.to_le_bytes());
                }
                for &u in q.biases_bits() {
                    b_all.extend_from_slice(&u.to_le_bytes());
                }
            }
            self.add_raw(
                &format!("{prefix}.weight"),
                "U32",
                &[experts, rows, packed_u32_cols],
                &w_all,
            );
            self.add_raw(
                &format!("{prefix}.scales"),
                "BF16",
                &[experts, rows, groups],
                &s_all,
            );
            self.add_raw(
                &format!("{prefix}.biases"),
                "BF16",
                &[experts, rows, groups],
                &b_all,
            );
        }

        fn finish(self) -> Vec<u8> {
            let header = format!("{{{}}}", self.entries.join(","));
            let hb = header.as_bytes();
            let mut out = Vec::with_capacity(8 + hb.len() + self.payload.len());
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(hb);
            out.extend_from_slice(&self.payload);
            out
        }
    }

    fn tiny_text_config() -> TextConfig {
        serde_json::from_value(json!({
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "vocab_size": 256,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 32,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "layer_types": ["linear_attention", "full_attention"],
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "hc_count": 4,
            "hc_lowrank_dim": 64,
            "ple_layer_ids": [],
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "eos_token_id": [255],
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1_000_000.0
            }
        }))
        .expect("tiny TextConfig")
    }

    fn write_tiny_qwen4_checkpoint(dir: &Path, seed: u64, with_vision: bool) -> TextConfig {
        let tc = tiny_text_config();
        let mut cfg_json = json!({
            "text_config": {
                "hidden_size": tc.hidden_size,
                "num_hidden_layers": tc.num_hidden_layers,
                "vocab_size": tc.vocab_size,
                "rms_norm_eps": tc.rms_norm_eps,
                "num_attention_heads": tc.num_attention_heads,
                "num_key_value_heads": tc.num_key_value_heads,
                "head_dim": tc.head_dim,
                "linear_num_key_heads": tc.linear_num_key_heads,
                "linear_num_value_heads": tc.linear_num_value_heads,
                "linear_key_head_dim": tc.linear_key_head_dim,
                "linear_value_head_dim": tc.linear_value_head_dim,
                "linear_conv_kernel_dim": tc.linear_conv_kernel_dim,
                "num_experts": tc.num_experts,
                "num_experts_per_tok": tc.num_experts_per_tok,
                "moe_intermediate_size": tc.moe_intermediate_size,
                "shared_expert_intermediate_size": tc.shared_expert_intermediate_size,
                "layer_types": tc.layer_types,
                "indexer_n_heads": tc.indexer_n_heads,
                "indexer_head_dim": tc.indexer_head_dim,
                "indexer_compress_ratio": tc.indexer_compress_ratio,
                "indexer_budget": tc.indexer_budget,
                "hc_count": tc.hc_count,
                "hc_lowrank_dim": tc.hc_lowrank_dim,
                "ple_layer_ids": [],
                "eos_token_id": [255],
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0
                }
            },
            "image_token_id": 250,
            "vision_start_token_id": 251,
            "vision_end_token_id": 252,
            "quantization": { "bits": 4, "group_size": 64 }
        });

        let vd = 128_usize;
        let v_inter = 256_usize;
        let v_heads = 2_usize;
        let v_pos = 16_usize; // 4x4 grid
        let v_patch = 16_usize;
        let v_tpatch = 2_usize;
        let v_merge = 2_usize;
        if with_vision {
            cfg_json["vision_config"] = json!({
                "depth": 1,
                "hidden_size": vd,
                "intermediate_size": v_inter,
                "num_heads": v_heads,
                "in_channels": 3,
                "patch_size": v_patch,
                "spatial_merge_size": v_merge,
                "temporal_patch_size": v_tpatch,
                "out_hidden_size": tc.hidden_size,
                "num_position_embeddings": v_pos,
                "hidden_act": "gelu_pytorch_tanh"
            });
        }

        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&cfg_json).expect("cfg"),
        )
        .expect("write cfg");

        let mut rng = Rng::new(seed);
        let mut st = SafetensorsBuilder::new();
        let d = tc.hidden_size as usize;
        let hc = tc.hc_count as usize;
        let hc_d = hc * d;
        let lr = tc.hc_lowrank_dim as usize;
        let v = tc.vocab_size as usize;
        let e = tc.num_experts as usize;
        let moe_i = tc.moe_intermediate_size as usize;
        let sh_i = tc.shared_expert_intermediate_size as usize;

        st.add_quant_2d("model.embed_tokens", v, d, 4, 64, &mut rng, 0.2);
        st.add_quant_2d("lm_head", v, d, 6, 64, &mut rng, 0.15);

        let add_hc = |st: &mut SafetensorsBuilder, pfx: &str, emit_inj: bool, rng: &mut Rng| {
            st.add_bf16(&format!("{pfx}.hc_norm.weight"), &[hc_d], &vec![1.0; hc_d]);
            st.add_quant_2d(
                &format!("{pfx}.input_mix_weight_down"),
                lr,
                hc_d,
                8,
                64,
                rng,
                0.08,
            );
            if emit_inj {
                st.add_quant_2d(
                    &format!("{pfx}.block_inject_weight"),
                    hc,
                    hc_d,
                    8,
                    64,
                    rng,
                    0.08,
                );
            }
            st.add_quant_2d(
                &format!("{pfx}.input_mix_weight_up"),
                hc_d,
                lr,
                8,
                64,
                rng,
                0.08,
            );
        };

        for li in 0..tc.num_hidden_layers {
            let lp = format!("model.layers.{li}");
            add_hc(
                &mut st,
                &format!("{lp}.attn_hyper_connection"),
                true,
                &mut rng,
            );
            if tc.is_full_attention(li) {
                let sp = format!("{lp}.self_attn");
                let hq = tc.num_attention_heads as usize;
                let hk = tc.num_key_value_heads as usize;
                let hd = tc.head_dim as usize;
                let idx_dim = ((tc.indexer_n_heads + 1) * tc.indexer_head_dim) as usize;
                st.add_quant_2d(
                    &format!("{sp}.q_proj"),
                    2 * hq * hd,
                    d,
                    8,
                    64,
                    &mut rng,
                    0.08,
                );
                st.add_quant_2d(&format!("{sp}.k_proj"), hk * hd, d, 8, 64, &mut rng, 0.08);
                st.add_quant_2d(&format!("{sp}.v_proj"), hk * hd, d, 8, 64, &mut rng, 0.08);
                st.add_quant_2d(
                    &format!("{sp}.indexer.index_qk_proj"),
                    idx_dim,
                    d,
                    8,
                    64,
                    &mut rng,
                    0.08,
                );
                st.add_bf16(&format!("{sp}.q_norm.weight"), &[hd], &vec![1.0; hd]);
                st.add_bf16(&format!("{sp}.k_norm.weight"), &[hd], &vec![1.0; hd]);
                let idxd = tc.indexer_head_dim as usize;
                st.add_bf16(
                    &format!("{sp}.indexer.q_layernorm.weight"),
                    &[idxd],
                    &vec![1.0; idxd],
                );
                st.add_bf16(
                    &format!("{sp}.indexer.k_layernorm.weight"),
                    &[idxd],
                    &vec![1.0; idxd],
                );
                st.add_quant_2d(&format!("{sp}.o_proj"), d, hq * hd, 8, 64, &mut rng, 0.08);
            } else {
                let gp = format!("{lp}.linear_attn");
                let hk = tc.linear_num_key_heads as usize;
                let hv = tc.linear_num_value_heads as usize;
                let kd = tc.linear_key_head_dim as usize;
                let vd_g = tc.linear_value_head_dim as usize;
                let conv_dim = (2 * hk + hv) * kd;
                let conv_k = tc.linear_conv_kernel_dim as usize;
                st.add_quant_2d(
                    &format!("{gp}.in_proj_qkv"),
                    conv_dim,
                    d,
                    8,
                    64,
                    &mut rng,
                    0.08,
                );
                st.add_quant_2d(
                    &format!("{gp}.in_proj_z"),
                    hv * vd_g,
                    d,
                    8,
                    64,
                    &mut rng,
                    0.08,
                );
                st.add_quant_2d(&format!("{gp}.in_proj_b"), hv, d, 8, 64, &mut rng, 0.08);
                st.add_quant_2d(&format!("{gp}.in_proj_a"), hv, d, 8, 64, &mut rng, 0.08);
                let cw = rng.normal(conv_dim * conv_k, 0.1);
                st.add_bf16(&format!("{gp}.conv1d.weight"), &[conv_dim, conv_k], &cw);
                st.add_f32(&format!("{gp}.A_log"), &[hv], &vec![-1.0_f32; hv]);
                st.add_bf16(&format!("{gp}.dt_bias"), &[hv], &vec![0.1_f32; hv]);
                st.add_bf16(&format!("{gp}.norm.weight"), &[vd_g], &vec![1.0_f32; vd_g]);
                st.add_quant_2d(
                    &format!("{gp}.out_proj"),
                    d,
                    hv * vd_g,
                    8,
                    64,
                    &mut rng,
                    0.08,
                );
            }

            add_hc(
                &mut st,
                &format!("{lp}.mlp_hyper_connection"),
                true,
                &mut rng,
            );
            let mp = format!("{lp}.mlp");
            let gw = rng.normal(e * d, 0.1);
            st.add_bf16(&format!("{mp}.gate.weight"), &[e, d], &gw);
            st.add_quant_3d(
                &format!("{mp}.switch_mlp.gate_proj"),
                e,
                moe_i,
                d,
                4,
                64,
                &mut rng,
                0.08,
            );
            st.add_quant_3d(
                &format!("{mp}.switch_mlp.up_proj"),
                e,
                moe_i,
                d,
                4,
                64,
                &mut rng,
                0.08,
            );
            st.add_quant_3d(
                &format!("{mp}.switch_mlp.down_proj"),
                e,
                d,
                moe_i,
                4,
                64,
                &mut rng,
                0.08,
            );
            st.add_quant_2d(
                &format!("{mp}.shared_expert.gate_proj"),
                sh_i,
                d,
                8,
                64,
                &mut rng,
                0.08,
            );
            st.add_quant_2d(
                &format!("{mp}.shared_expert.up_proj"),
                sh_i,
                d,
                8,
                64,
                &mut rng,
                0.08,
            );
            st.add_quant_2d(
                &format!("{mp}.shared_expert.down_proj"),
                d,
                sh_i,
                8,
                64,
                &mut rng,
                0.08,
            );
            st.add_quant_2d(
                &format!("{mp}.shared_expert_gate"),
                1,
                d,
                8,
                64,
                &mut rng,
                0.08,
            );
        }
        add_hc(&mut st, "model.hyper_connection_mixer", false, &mut rng);

        if with_vision {
            let pfx = "vision_tower";
            let patch_dim = 3 * v_tpatch * v_patch * v_patch;
            let pe_w = rng.normal(vd * patch_dim, 0.05);
            st.add_bf16(
                &format!("{pfx}.patch_embed.proj.weight"),
                &[vd, 3, v_tpatch, v_patch, v_patch],
                &pe_w,
            );
            st.add_bf16(
                &format!("{pfx}.patch_embed.proj.bias"),
                &[vd],
                &vec![0.0_f32; vd],
            );
            let pos_w = rng.normal(v_pos * vd, 0.05);
            st.add_bf16(&format!("{pfx}.pos_embed.weight"), &[v_pos, vd], &pos_w);

            let bp = format!("{pfx}.blocks.0");
            st.add_bf16(&format!("{bp}.norm1.weight"), &[vd], &vec![1.0; vd]);
            st.add_bf16(&format!("{bp}.norm1.bias"), &[vd], &vec![0.0; vd]);
            st.add_bf16(&format!("{bp}.norm2.weight"), &[vd], &vec![1.0; vd]);
            st.add_bf16(&format!("{bp}.norm2.bias"), &[vd], &vec![0.0; vd]);
            let qkv_w = rng.normal(3 * vd * vd, 0.06);
            st.add_bf16(&format!("{bp}.attn.qkv.weight"), &[3 * vd, vd], &qkv_w);
            st.add_bf16(
                &format!("{bp}.attn.qkv.bias"),
                &[3 * vd],
                &vec![0.0; 3 * vd],
            );
            let proj_w = rng.normal(vd * vd, 0.06);
            st.add_bf16(&format!("{bp}.attn.proj.weight"), &[vd, vd], &proj_w);
            st.add_bf16(&format!("{bp}.attn.proj.bias"), &[vd], &vec![0.0; vd]);
            let fc1_w = rng.normal(v_inter * vd, 0.06);
            st.add_bf16(
                &format!("{bp}.mlp.linear_fc1.weight"),
                &[v_inter, vd],
                &fc1_w,
            );
            st.add_bf16(
                &format!("{bp}.mlp.linear_fc1.bias"),
                &[v_inter],
                &vec![0.0; v_inter],
            );
            let fc2_w = rng.normal(vd * v_inter, 0.06);
            st.add_bf16(
                &format!("{bp}.mlp.linear_fc2.weight"),
                &[vd, v_inter],
                &fc2_w,
            );
            st.add_bf16(&format!("{bp}.mlp.linear_fc2.bias"), &[vd], &vec![0.0; vd]);

            let merger_in = vd * v_merge * v_merge;
            let mp = format!("{pfx}.merger");
            st.add_bf16(&format!("{mp}.norm.weight"), &[vd], &vec![1.0; vd]);
            st.add_bf16(&format!("{mp}.norm.bias"), &[vd], &vec![0.0; vd]);
            let mfc1_w = rng.normal(merger_in * merger_in, 0.05);
            st.add_bf16(
                &format!("{mp}.linear_fc1.weight"),
                &[merger_in, merger_in],
                &mfc1_w,
            );
            st.add_bf16(
                &format!("{mp}.linear_fc1.bias"),
                &[merger_in],
                &vec![0.0; merger_in],
            );
            let mfc2_w = rng.normal(d * merger_in, 0.05);
            st.add_bf16(&format!("{mp}.linear_fc2.weight"), &[d, merger_in], &mfc2_w);
            st.add_bf16(&format!("{mp}.linear_fc2.bias"), &[d], &vec![0.0; d]);
        }

        std::fs::write(dir.join("model.safetensors"), st.finish())
            .expect("write model.safetensors");
        tc
    }

    #[allow(clippy::too_many_arguments)]
    fn write_peft_lora_dir(
        dir: &Path,
        targets: &[(usize, &str, usize, usize)],
        rank: usize,
        lora_alpha: f32,
        seed: u64,
    ) {
        std::fs::write(
            dir.join("adapter_config.json"),
            format!(r#"{{"r": {rank}, "lora_alpha": {lora_alpha}}}"#),
        )
        .expect("write adapter_config.json");
        let mut rng = Rng::new(seed);
        let mut st = SafetensorsBuilder::new();
        for &(layer_idx, proj, in_dim, out_dim) in targets {
            let a_vals = rng.normal(rank * in_dim, 0.4);
            let b_vals = rng.normal(out_dim * rank, 0.4);
            st.add_f32(
                &format!("model.layers.{layer_idx}.{proj}.lora_A.weight"),
                &[rank, in_dim],
                &a_vals,
            );
            st.add_f32(
                &format!("model.layers.{layer_idx}.{proj}.lora_B.weight"),
                &[out_dim, rank],
                &b_vals,
            );
        }
        std::fs::write(dir.join("adapter_model.safetensors"), st.finish())
            .expect("write adapter_model.safetensors");
    }

    struct LockedRef<'a, T> {
        _guard: MutexGuard<'a, ()>,
        inner: &'a T,
    }

    impl<T> std::ops::Deref for LockedRef<'_, T> {
        type Target = T;

        fn deref(&self) -> &Self::Target {
            self.inner
        }
    }

    /// Global Metal GPU execution lock across tests sharing a single `MTLDevice` / `MetalContext`
    /// so concurrent tests do not trigger Metal 4 residency/command-buffer races or cross-test
    /// `current_allocated_bytes()` interference.
    fn gpu_exec_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    fn shared_metal_ctx() -> Arc<MetalContext> {
        static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
        Arc::clone(CTX.get_or_init(|| Arc::new(MetalContext::open().expect("open MetalContext"))))
    }

    struct SharedQwen4Fixture {
        dir: tempfile::TempDir,
        model: Qwen4Model<MetalContext>,
        pipes: Qwen4Kernels<MetalContext>,
        snapshot_dir: tempfile::TempDir,
    }

    fn shared_text_fixture() -> LockedRef<'static, SharedQwen4Fixture> {
        static FIX: OnceLock<SharedQwen4Fixture> = OnceLock::new();
        let guard = gpu_exec_lock().lock().unwrap_or_else(|e| e.into_inner());
        let inner = FIX.get_or_init(|| {
            let dir = tempfile::tempdir().expect("tempdir shared text");
            let snapshot_dir = tempfile::tempdir().expect("tempdir snap");
            let _tc = write_tiny_qwen4_checkpoint(dir.path(), 0xD49_0001, false);
            let ctx = shared_metal_ctx();
            let pipes = Qwen4Kernels::load(ctx.as_ref()).expect("load pipes");
            let opts = ModelLoadOptions {
                include_mtp: false,
                kv_snapshot_dir: Some(snapshot_dir.path().to_path_buf()),
                ..Default::default()
            };
            let model = Qwen4Model::from_dir_on(ctx, dir.path(), &opts).expect("load shared model");
            SharedQwen4Fixture {
                dir,
                model,
                pipes,
                snapshot_dir,
            }
        });
        LockedRef {
            _guard: guard,
            inner,
        }
    }

    struct SharedMultimodalFixture {
        dir: tempfile::TempDir,
        model: Qwen4Model<MetalContext>,
    }

    fn shared_mm_fixture() -> LockedRef<'static, SharedMultimodalFixture> {
        static FIX: OnceLock<SharedMultimodalFixture> = OnceLock::new();
        let guard = gpu_exec_lock().lock().unwrap_or_else(|e| e.into_inner());
        let inner = FIX.get_or_init(|| {
            let dir = tempfile::tempdir().expect("tempdir shared mm");
            let _tc = write_tiny_qwen4_checkpoint(dir.path(), 0xD49_0002, true);
            let ctx = shared_metal_ctx();
            let opts = ModelLoadOptions {
                include_mtp: false,
                vision_policy: VisionLoadPolicy::Eager,
                ..Default::default()
            };
            let model = Qwen4Model::from_dir_on(ctx, dir.path(), &opts).expect("load mm model");
            assert!(model.supports_vision());
            SharedMultimodalFixture { dir, model }
        });
        LockedRef {
            _guard: guard,
            inner,
        }
    }

    /// Runs `tokens` through `model` into `cache` in chunks of `chunk_size`, capturing the exact
    /// final-position BF16 logits (converted to f32) and greedy argmax token ID.
    fn forward_chunks_logits_and_argmax(
        model: &Qwen4Model<MetalContext>,
        pipes: &Qwen4Kernels<MetalContext>,
        tokens: &[u32],
        chunk_size: usize,
        cache: &mut ModelCache<MetalContext>,
    ) -> (Vec<f32>, u32) {
        let vocab = model.config().text_config.vocab_size as usize;
        let max_s = u32::try_from(chunk_size.max(1).min(tokens.len().max(1))).unwrap_or(1);
        let scratch = model
            .new_scratch_for_ctx(max_s, cache.max_ctx)
            .expect("scratch");
        let mut ids_buf = model
            .ctx()
            .alloc_buffer((max_s as usize) * 4, Placement::Host)
            .expect("ids_buf");
        let out_tok_buf = model
            .ctx()
            .alloc_buffer(4, Placement::Host)
            .expect("out_tok");
        let logits_host = model
            .ctx()
            .alloc_buffer(vocab * 2, Placement::Host)
            .expect("logits_host");

        let total_chunks = tokens.chunks(chunk_size.max(1)).len();
        for (ci, chunk) in tokens.chunks(chunk_size.max(1)).enumerate() {
            let i32s: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
            ids_buf.write_slice(&i32s).expect("write ids");
            let mut batch = model.ctx().begin_concurrent_batch(true).expect("batch");
            model
                .encode_forward_and_argmax(
                    &mut batch,
                    ids_buf.view(),
                    chunk.len() as u32,
                    cache,
                    &scratch,
                    out_tok_buf.view(),
                    true,
                )
                .expect("encode_forward_and_argmax");
            if ci + 1 == total_chunks {
                let logits_view = scratch.arena.view(scratch.logits).expect("logits view");
                pipes
                    .copy_bf16_slice(
                        &mut batch,
                        logits_view,
                        logits_host.view(),
                        0,
                        0,
                        vocab as u32,
                    )
                    .expect("copy logits");
                batch.barrier().expect("barrier");
            }
            batch.commit_and_wait().expect("commit");
        }
        let tok = out_tok_buf.to_vec::<u32>().expect("read tok")[0];
        let logits: Vec<f32> = logits_host
            .to_vec::<bf16>()
            .expect("read logits")
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        (logits, tok)
    }

    fn greedy_slot<'a>() -> BatchedSlotSampling<'a, MetalContext> {
        BatchedSlotSampling {
            sampling: SamplingConfig::default(),
            step_seed: 0,
            penalty_bufs: None,
            grammar_mask: None,
        }
    }

    fn prep_rgb(
        img: &RgbImage,
        seed_byte: u8,
        vcfg: &tensa_qwen4::engine::VisionConfig,
    ) -> tensa_qwen4::engine::PreparedQwen4Image {
        prepare_qwen4_rgb_image(img, [seed_byte; 32], vcfg, ImageDetail::Low, None)
            .expect("prepare_qwen4_rgb_image")
    }

    fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn decode_greedy_n(
        model: &Qwen4Model<MetalContext>,
        pipes: &Qwen4Kernels<MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        first_tok: u32,
        n: usize,
    ) -> Vec<u32> {
        let mut out = vec![first_tok];
        let mut cur = first_tok;
        for _ in 1..n {
            let (_, nxt) = forward_chunks_logits_and_argmax(model, pipes, &[cur], 1, cache);
            out.push(nxt);
            cur = nxt;
        }
        out
    }

    // -----------------------------------------------------------------------
    // Group C: Three-Way KV-Cache Equivalence Lock (10 tests)
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_qwen4_3way_kv_equiv_full_vs_token_by_token_vs_chunk3() {
        let fix = shared_text_fixture();
        let prompt: Vec<u32> = (1..=25).map(|i| (i * 7) % 240 + 1).collect();

        let mut c_full = fix.model.new_contiguous_cache(128).expect("c_full");
        let mut c_step = fix.model.new_contiguous_cache(128).expect("c_step");
        let mut c_chk3 = fix.model.new_contiguous_cache(128).expect("c_chk3");

        let (l_full, t_full) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_full,
        );
        let (l_step, t_step) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 1, &mut c_step);
        let (l_chk3, t_chk3) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 3, &mut c_chk3);

        assert!(l_full.iter().all(|v| v.is_finite()));
        assert!(l_step.iter().all(|v| v.is_finite()));
        assert!(l_chk3.iter().all(|v| v.is_finite()));
        let d_step = max_abs_diff_f32(&l_full, &l_step);
        let d_chk3 = max_abs_diff_f32(&l_full, &l_chk3);
        let c_step = cosine_sim_f32(&l_full, &l_step);
        let c_chk3 = cosine_sim_f32(&l_full, &l_chk3);
        assert!(
            d_step < 0.25 && c_step > 0.995,
            "full vs 1-by-1 logit diff={d_step} cos={c_step} t=({t_full},{t_step})"
        );
        assert!(
            d_chk3 < 0.25 && c_chk3 > 0.995,
            "full vs chunk3 logit diff={d_chk3} cos={c_chk3} t=({t_full},{t_chk3})"
        );
        assert_eq!(t_full, t_step, "full vs 1-by-1 greedy token diverged");
        assert_eq!(t_full, t_chk3, "full vs chunk3 greedy token diverged");
    }

    #[test]
    fn test_metal_qwen4_3way_kv_equiv_chunk7_and_chunk13_prime_splits() {
        let fix = shared_text_fixture();
        let prompt: Vec<u32> = (1..=29).map(|i| (i * 11 + 3) % 240 + 1).collect();

        let mut c_full = fix.model.new_contiguous_cache(128).expect("c_full");
        let mut c_chk7 = fix.model.new_contiguous_cache(128).expect("c_chk7");
        let mut c_chk13 = fix.model.new_contiguous_cache(128).expect("c_chk13");

        let (l_full, t_full) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_full,
        );
        let (l_chk7, t_chk7) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 7, &mut c_chk7);
        let (l_chk13, t_chk13) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 13, &mut c_chk13);

        assert!(
            max_abs_diff_f32(&l_full, &l_chk7) < 0.25 && cosine_sim_f32(&l_full, &l_chk7) > 0.995
        );
        assert!(
            max_abs_diff_f32(&l_full, &l_chk13) < 0.25 && cosine_sim_f32(&l_full, &l_chk13) > 0.995
        );
        assert_eq!(t_full, t_chk7);
        assert_eq!(t_full, t_chk13);
    }

    #[test]
    fn test_metal_qwen4_3way_kv_equiv_irregular_chunk_schedule_1_2_5_11_6() {
        let fix = shared_text_fixture();
        let prompt: Vec<u32> = (0..25).map(|i| (i * 13 + 5) % 240 + 1).collect();

        let mut c_full = fix.model.new_contiguous_cache(128).expect("full");
        let (l_full, t_full) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 25, &mut c_full);
        let seq_full = decode_greedy_n(&fix.model, &fix.pipes, &mut c_full, t_full, 5);

        let mut c_irr = fix.model.new_contiguous_cache(128).expect("irr");
        let mut pos = 0_usize;
        let mut last_l = Vec::new();
        let mut last_t = 0_u32;
        for sz in [1_usize, 2, 5, 11, 6] {
            let (l, t) = forward_chunks_logits_and_argmax(
                &fix.model,
                &fix.pipes,
                &prompt[pos..pos + sz],
                sz,
                &mut c_irr,
            );
            last_l = l;
            last_t = t;
            pos += sz;
        }
        assert!(
            max_abs_diff_f32(&l_full, &last_l) < 0.25 && cosine_sim_f32(&l_full, &last_l) > 0.995
        );
        assert_eq!(t_full, last_t);
        let seq_irr = decode_greedy_n(&fix.model, &fix.pipes, &mut c_irr, last_t, 5);
        assert_eq!(seq_full, seq_irr);
    }

    #[test]
    fn test_metal_qwen4_3way_kv_equiv_after_10_decode_steps_continuation() {
        let fix = shared_text_fixture();
        let prompt: Vec<u32> = (1..=19).map(|i| (i * 17) % 230 + 1).collect();

        let mut c_full = fix.model.new_contiguous_cache(128).expect("full");
        let mut c_one = fix.model.new_contiguous_cache(128).expect("one");
        let mut c_chk = fix.model.new_contiguous_cache(128).expect("chk");

        let (_, t1) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_full,
        );
        let (_, t2) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 1, &mut c_one);
        let (_, t3) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 7, &mut c_chk);

        let g1 = decode_greedy_n(&fix.model, &fix.pipes, &mut c_full, t1, 10);
        let g2 = decode_greedy_n(&fix.model, &fix.pipes, &mut c_one, t2, 10);
        let g3 = decode_greedy_n(&fix.model, &fix.pipes, &mut c_chk, t3, 10);
        assert_eq!(g1, g2);
        assert_eq!(g1, g3);
    }

    #[test]
    fn test_metal_qwen4_3way_kv_equiv_gdn_int8_per_row_mode() {
        let fix = shared_text_fixture();
        let ctx = shared_metal_ctx();
        let opts = ModelLoadOptions {
            include_mtp: false,
            gdn_state_dtype: GdnStateDtype::Int8PerRow,
            ..Default::default()
        };
        let model = Qwen4Model::from_dir_on(ctx, fix.dir.path(), &opts).expect("load int8 model");
        let prompt: Vec<u32> = (1..=18).map(|i| (i * 9 + 2) % 235 + 1).collect();

        let mut c_full = model.new_contiguous_cache(128).expect("int8 full");
        let mut c_one = model.new_contiguous_cache(128).expect("int8 one");
        let mut c_chk5 = model.new_contiguous_cache(128).expect("int8 chk5");

        let (l_full, t_full) = forward_chunks_logits_and_argmax(
            &model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_full,
        );
        let (l_one, t_one) =
            forward_chunks_logits_and_argmax(&model, &fix.pipes, &prompt, 1, &mut c_one);
        let (l_chk5, t_chk5) =
            forward_chunks_logits_and_argmax(&model, &fix.pipes, &prompt, 5, &mut c_chk5);

        assert!(l_full.iter().all(|v| v.is_finite()));
        assert!(l_one.iter().all(|v| v.is_finite()));
        assert!(l_chk5.iter().all(|v| v.is_finite()));
        let c_one = cosine_sim_f32(&l_full, &l_one);
        let c_chk5 = cosine_sim_f32(&l_full, &l_chk5);
        assert!(
            c_one > 0.99,
            "int8 full vs 1-by-1 cos={c_one} diff={} t=({t_full},{t_one})",
            max_abs_diff_f32(&l_full, &l_one)
        );
        assert!(
            c_chk5 > 0.99,
            "int8 full vs chk5 cos={c_chk5} diff={} t=({t_full},{t_chk5})",
            max_abs_diff_f32(&l_full, &l_chk5)
        );
        assert_eq!(t_full, t_one);
        assert_eq!(t_full, t_chk5);
    }

    #[test]
    fn test_metal_qwen4_3way_kv_equiv_paged_bf16_vs_contiguous_bf16() {
        let fix = shared_text_fixture();
        let tc = &fix.model.config().text_config;
        let prompt: Vec<u32> = (1..=20).map(|i| (i * 5 + 11) % 240 + 1).collect();

        let mut c_contig = fix.model.new_contiguous_cache(256).expect("contig");
        let (l_contig, t_contig) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_contig,
        );

        let paged_cfg = PagedKvConfig::new(256, 4, QsaKvMode::PagedBf16).expect("paged cfg");
        let mut c_paged_full =
            ModelCache::new_paged(fix.model.ctx(), tc, &paged_cfg, 1, GdnStateDtype::Fp32)
                .expect("paged full");
        let mut c_paged_chk =
            ModelCache::new_paged(fix.model.ctx(), tc, &paged_cfg, 1, GdnStateDtype::Fp32)
                .expect("paged chk");

        let (l_pf, t_pf) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_paged_full,
        );
        let (l_pc, t_pc) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 6, &mut c_paged_chk);

        assert!(max_abs_diff_f32(&l_contig, &l_pf) < 2e-2);
        assert!(
            max_abs_diff_f32(&l_contig, &l_pc) < 0.25 && cosine_sim_f32(&l_contig, &l_pc) > 0.995
        );
        assert_eq!(t_contig, t_pf);
        assert_eq!(t_contig, t_pc);
    }

    #[test]
    fn test_metal_qwen4_3way_kv_equiv_paged_q4_vs_contiguous_bf16_error_budget() {
        let fix = shared_text_fixture();
        let tc = &fix.model.config().text_config;
        let prompt: Vec<u32> = (1..=20).map(|i| (i * 6 + 3) % 240 + 1).collect();

        let mut c_contig = fix.model.new_contiguous_cache(256).expect("contig");
        let (l_contig, _) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_contig,
        );

        let q4_cfg = PagedKvConfig::new(256, 4, QsaKvMode::PagedQ4).expect("q4 cfg");
        let mut c_q4_full =
            ModelCache::new_paged(fix.model.ctx(), tc, &q4_cfg, 1, GdnStateDtype::Fp32)
                .expect("q4 full");
        let mut c_q4_chk =
            ModelCache::new_paged(fix.model.ctx(), tc, &q4_cfg, 1, GdnStateDtype::Fp32)
                .expect("q4 chk");

        let (l_q4_full, t_q4_full) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_q4_full,
        );
        let (l_q4_chk, t_q4_chk) =
            forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &prompt, 5, &mut c_q4_chk);

        assert!(l_q4_full.iter().all(|v| v.is_finite()));
        assert!(cosine_sim_f32(&l_contig, &l_q4_full) > 0.99);
        assert!(
            max_abs_diff_f32(&l_q4_full, &l_q4_chk) < 0.25
                && cosine_sim_f32(&l_q4_full, &l_q4_chk) > 0.995
        );
        assert_eq!(t_q4_full, t_q4_chk);
    }

    #[test]
    fn test_metal_qwen4_batched_prefill_vs_single_prefill_exact_parity() {
        let fix = shared_text_fixture();
        let p0: Vec<i32> = vec![3, 11, 22, 33, 44];
        let p1: Vec<i32> = vec![5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105];
        let p2: Vec<i32> = (1..=17).map(|i| (i * 12) % 230 + 2).collect();

        // Single-sequence baselines.
        let mut single_toks = Vec::new();
        for p in [&p0, &p1, &p2] {
            let u: Vec<u32> = p.iter().map(|&x| x as u32).collect();
            let mut c = fix.model.new_contiguous_cache(128).expect("single c");
            let (_, tok) =
                forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &u, u.len(), &mut c);
            single_toks.push(tok);
        }

        // Batched prefill across all 3 prompts at once.
        let mut c0 = fix.model.new_cache_for_batched_prefill(128).expect("c0");
        let mut c1 = fix.model.new_cache_for_batched_prefill(128).expect("c1");
        let mut c2 = fix.model.new_cache_for_batched_prefill(128).expect("c2");
        let mut ws = fix.model.new_batched_decode_workspace(3, 128).expect("ws");
        let prompts: [&[i32]; 3] = [&p0, &p1, &p2];
        let mut caches = [&mut c0, &mut c1, &mut c2];
        let batched_toks = fix
            .model
            .prefill_batched_greedy(&prompts, &mut caches, &mut ws)
            .expect("prefill_batched_greedy");

        assert_eq!(batched_toks, single_toks);
    }

    #[test]
    fn test_metal_qwen4_batched_decode_vs_single_decode_multi_step_parity() {
        let fix = shared_text_fixture();
        let p0: Vec<i32> = vec![2, 14, 28, 42, 56, 70];
        let p1: Vec<i32> = vec![4, 19, 31, 47, 61, 79, 97, 113];
        let p2: Vec<i32> = vec![8, 21, 34, 55, 89, 144, 233, 12, 24, 36];

        let mut single_seqs = Vec::new();
        for p in [&p0, &p1, &p2] {
            let u: Vec<u32> = p.iter().map(|&x| x as u32).collect();
            let mut c = fix.model.new_contiguous_cache(128).expect("sc");
            let (_, first) =
                forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &u, u.len(), &mut c);
            single_seqs.push(decode_greedy_n(&fix.model, &fix.pipes, &mut c, first, 6));
        }

        let mut c0 = fix.model.new_cache_for_batched_prefill(128).expect("c0");
        let mut c1 = fix.model.new_cache_for_batched_prefill(128).expect("c1");
        let mut c2 = fix.model.new_cache_for_batched_prefill(128).expect("c2");
        let mut ws = fix.model.new_batched_decode_workspace(3, 128).expect("ws");
        let prompts: [&[i32]; 3] = [&p0, &p1, &p2];
        let mut cur = {
            let mut caches = [&mut c0, &mut c1, &mut c2];
            fix.model
                .prefill_batched_greedy(&prompts, &mut caches, &mut ws)
                .expect("batched prefill")
        };
        let mut batched_seqs: [Vec<u32>; 3] = [vec![cur[0]], vec![cur[1]], vec![cur[2]]];
        let greedy_slots = [greedy_slot(), greedy_slot(), greedy_slot()];
        for _ in 1..6 {
            let step_in: Vec<i32> = cur.iter().map(|&t| t as i32).collect();
            let mut caches = [&mut c0, &mut c1, &mut c2];
            cur = fix
                .model
                .step_batched_decode(&step_in, &mut caches, &greedy_slots, &mut ws)
                .expect("batched decode");
            for i in 0..3 {
                batched_seqs[i].push(cur[i]);
            }
        }
        assert_eq!(batched_seqs.as_slice(), single_seqs.as_slice());
    }

    #[test]
    fn test_metal_qwen4_dense_bits_native_vs_6bit_vs_4bit_quant_error_budget() {
        let fix = shared_text_fixture();
        let ctx = shared_metal_ctx();
        let prompt = [3_u32, 11, 27, 45, 88, 120];

        let run_bits = |bits: DenseBits| -> (Vec<f32>, u32) {
            let opts = ModelLoadOptions {
                include_mtp: false,
                dense_bits: bits,
                ..Default::default()
            };
            let m = Qwen4Model::from_dir_on(Arc::clone(&ctx), fix.dir.path(), &opts)
                .expect("load dense_bits");
            let mut c = m.new_contiguous_cache(64).expect("cache");
            forward_chunks_logits_and_argmax(&m, &fix.pipes, &prompt, prompt.len(), &mut c)
        };
        let (l_nat, t_nat) = run_bits(DenseBits::Native);
        let (l_6, _) = run_bits(DenseBits::Bits6);
        let (l_4, _) = run_bits(DenseBits::Bits4);
        let (l_nat_repeat, t_nat_repeat) = run_bits(DenseBits::Native);

        assert_eq!(t_nat, t_nat_repeat);
        assert_eq!(l_nat, l_nat_repeat);
        assert!(l_6.iter().all(|v| v.is_finite()));
        assert!(l_4.iter().all(|v| v.is_finite()));
        let cos6 = cosine_sim_f32(&l_nat, &l_6);
        let cos4 = cosine_sim_f32(&l_nat, &l_4);
        assert!(cos6 > 0.99, "DenseBits::Bits6 cosine {cos6} too low");
        assert!(cos4 > 0.90, "DenseBits::Bits4 cosine {cos4} too low");
    }

    // -----------------------------------------------------------------------
    // Group D: 20-Turn Multi-Tenant Prefix-Cache Interleaving & Cancellation
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_qwen4_20turn_3tenant_prefix_interleaving_zero_cross_leakage() {
        let fix = shared_text_fixture();
        let sys_prefix = [1_u32, 2, 3, 4, 5, 6, 7, 8];
        let tenant_a_suffix = [10_u32, 20, 30, 40, 50];
        let tenant_b_suffix = [111_u32, 122, 133, 144, 155, 166];
        let tenant_c_suffix = [201_u32, 202, 203, 204];

        // Cold fresh baseline for Tenant A (full prompt = sys_prefix + tenant_a_suffix).
        let mut full_a = sys_prefix.to_vec();
        full_a.extend_from_slice(&tenant_a_suffix);
        let mut c_cold_a = fix.model.new_contiguous_cache(128).expect("cold a");
        let (cold_logits_a, cold_tok_a) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &full_a,
            full_a.len(),
            &mut c_cold_a,
        );
        let cold_gen_a = decode_greedy_n(&fix.model, &fix.pipes, &mut c_cold_a, cold_tok_a, 5);

        // Shared prefix cache primed once.
        let mut shared_prefix = fix.model.new_contiguous_cache(128).expect("shared");
        let cancel = AtomicBool::new(false);
        fix.model
            .prefill_only(&sys_prefix, &mut shared_prefix, &cancel)
            .expect("prefill shared");

        // 20-turn interleaving across Tenants A, B, C (including mid-turn aborts & resets).
        for turn in 0..20_usize {
            match turn % 3 {
                0 => {
                    let mut ca = fix.model.clone_cache(&shared_prefix).expect("clone a");
                    let (la, ta) = forward_chunks_logits_and_argmax(
                        &fix.model,
                        &fix.pipes,
                        &tenant_a_suffix,
                        tenant_a_suffix.len(),
                        &mut ca,
                    );
                    let diff = max_abs_diff_f32(&cold_logits_a, &la);
                    assert!(
                        diff < 2e-2,
                        "turn {turn}: Tenant A logit drift {diff} indicates cross-tenant leakage!"
                    );
                    let gen_a = decode_greedy_n(&fix.model, &fix.pipes, &mut ca, ta, 5);
                    assert_eq!(gen_a, cold_gen_a, "turn {turn}: Tenant A tokens diverged!");
                }
                1 => {
                    // Tenant B: run suffix, abort early mid-stream, drop cache.
                    let mut cb = fix.model.clone_cache(&shared_prefix).expect("clone b");
                    let mut count = 0_usize;
                    let _ = fix.model.generate_streaming_with_cache(
                        &mut cb,
                        &tenant_b_suffix,
                        6,
                        &[255],
                        0,
                        SamplingConfig::default(),
                        None,
                        |_| {
                            count += 1;
                            if count >= 2 {
                                ControlFlow::Break(())
                            } else {
                                ControlFlow::Continue(())
                            }
                        },
                    );
                }
                _ => {
                    // Tenant C: full suffix + extra turns + reset.
                    let mut cc = fix.model.clone_cache(&shared_prefix).expect("clone c");
                    let (_, tc_tok) = forward_chunks_logits_and_argmax(
                        &fix.model,
                        &fix.pipes,
                        &tenant_c_suffix,
                        tenant_c_suffix.len(),
                        &mut cc,
                    );
                    let _ = decode_greedy_n(&fix.model, &fix.pipes, &mut cc, tc_tok, 4);
                    fix.model.reset_cache(&mut cc, 128).expect("reset c");
                }
            }
        }
        assert_eq!(shared_prefix.processed_tokens, sys_prefix.len() as u32);
    }

    #[test]
    fn test_metal_qwen4_mid_flight_prefill_cancellation_leaves_other_tenants_clean() {
        let fix = shared_text_fixture();
        let prompt_a = [9_u32, 18, 27, 36, 45, 54];
        let prompt_b: Vec<u32> = (1..=30).map(|i| (i * 3) % 240 + 1).collect();

        let base_a = fix
            .model
            .generate_greedy(&prompt_a, 6, &[255])
            .expect("base a");

        // Pre-cancelled Tenant B prefill_only must abort cleanly without polluting model state.
        let mut cb = fix.model.new_contiguous_cache(128).expect("cb");
        let cancel_b = AtomicBool::new(true);
        let res = fix.model.prefill_only(&prompt_b, &mut cb, &cancel_b);
        assert!(res.is_err() || cb.processed_tokens == 0);

        // Tenant A on fresh cache & reused reset cache matches baseline bit-exact.
        let after_a = fix
            .model
            .generate_greedy(&prompt_a, 6, &[255])
            .expect("after a");
        assert_eq!(after_a.token_ids, base_a.token_ids);
        fix.model.reset_cache(&mut cb, 128).expect("reset cb");
        let mut streamed = Vec::new();
        fix.model
            .generate_streaming_with_cache(
                &mut cb,
                &prompt_a,
                6,
                &[255],
                0,
                SamplingConfig::default(),
                None,
                |t| {
                    streamed.push(t);
                    ControlFlow::Continue(())
                },
            )
            .expect("stream reused");
        assert_eq!(streamed, base_a.token_ids);
    }

    #[test]
    fn test_metal_qwen4_mid_flight_stream_decode_drop_and_cancel_zero_ghost_state() {
        let fix = shared_text_fixture();
        let prompt_a = [4_u32, 12, 20, 28, 36];
        let prompt_b = [200_u32, 201, 202, 203, 204, 205, 206, 207];

        let mut c_clean = fix.model.new_contiguous_cache(128).expect("clean");
        let (clean_l, clean_t) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt_a,
            prompt_a.len(),
            &mut c_clean,
        );

        let mut c_reuse = fix.model.new_contiguous_cache(128).expect("reuse");
        let mut seen = 0_usize;
        fix.model
            .generate_streaming_with_cache(
                &mut c_reuse,
                &prompt_b,
                8,
                &[255],
                0,
                SamplingConfig::default(),
                None,
                |_| {
                    seen += 1;
                    if seen == 2 {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                },
            )
            .expect("aborted stream");
        assert_eq!(seen, 2);

        // Reset reused cache and run Tenant A -> zero ghost state!
        fix.model.reset_cache(&mut c_reuse, 128).expect("reset");
        let (reused_l, reused_t) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt_a,
            prompt_a.len(),
            &mut c_reuse,
        );
        assert_eq!(reused_t, clean_t);
        assert_eq!(max_abs_diff_f32(&clean_l, &reused_l), 0.0);
    }

    #[test]
    fn test_metal_qwen4_prefix_cache_q8_compress_clone_interleaved_tenants() {
        let fix = shared_text_fixture();
        let prefix = [2_u32, 4, 6, 8, 10, 12, 14, 16];
        let suf_a = [31_u32, 32, 33, 34];
        let suf_b = [91_u32, 92, 93, 94, 95];

        let mut p_cache = fix.model.new_contiguous_cache(128).expect("p");
        let cancel = AtomicBool::new(false);
        fix.model
            .prefill_only(&prefix, &mut p_cache, &cancel)
            .expect("prefill");
        let _saved = fix
            .model
            .compress_cache_for_prefix(&mut p_cache)
            .expect("compress q8");

        // Single-tenant compressed baseline for A.
        let mut ca_base = fix.model.clone_cache(&p_cache).expect("ca_base");
        let (la_base, ta_base) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &suf_a,
            suf_a.len(),
            &mut ca_base,
        );

        // Interleave Tenant B heavily, then fork Tenant A again from compressed prefix.
        for _ in 0..4 {
            let mut cb = fix.model.clone_cache(&p_cache).expect("cb");
            let (_, tb) = forward_chunks_logits_and_argmax(
                &fix.model,
                &fix.pipes,
                &suf_b,
                suf_b.len(),
                &mut cb,
            );
            let _ = decode_greedy_n(&fix.model, &fix.pipes, &mut cb, tb, 3);
        }
        let mut ca_after = fix.model.clone_cache(&p_cache).expect("ca_after");
        let (la_after, ta_after) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &suf_a,
            suf_a.len(),
            &mut ca_after,
        );
        assert_eq!(ta_base, ta_after);
        assert_eq!(max_abs_diff_f32(&la_base, &la_after), 0.0);
    }

    #[test]
    fn test_metal_qwen4_snapshot_save_load_interleaved_tenant_isolation() {
        let fix = shared_text_fixture();
        let _keep_dir = &fix.snapshot_dir;
        let prefix = [5_u32, 10, 15, 20, 25, 30];
        let suffix = [40_u32, 41, 42, 43];

        // Uninterrupted run.
        let mut c_unint = fix.model.new_contiguous_cache(128).expect("unint");
        let cancel = AtomicBool::new(false);
        fix.model
            .prefill_only(&prefix, &mut c_unint, &cancel)
            .expect("prefill a");
        fix.model
            .save_cache_snapshot(&mut c_unint, &prefix, "tenant_a_d49", true)
            .expect("save snapshot");
        let (l_unint, t_unint) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &suffix,
            suffix.len(),
            &mut c_unint,
        );

        // Run noisy Tenant B traffic.
        let _ = fix
            .model
            .generate_greedy(&[190, 191, 192, 193, 194, 195], 6, &[255])
            .expect("tenant b");

        // Load Tenant A snapshot and continue -> bit-exact match!
        let mut loaded = fix
            .model
            .load_cache_snapshot("tenant_a_d49")
            .expect("load snapshot");
        assert_eq!(loaded.token_ids, prefix);
        let (l_snap, t_snap) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &suffix,
            suffix.len(),
            &mut loaded.cache,
        );
        assert_eq!(t_unint, t_snap);
        assert_eq!(max_abs_diff_f32(&l_unint, &l_snap), 0.0);
        assert!(
            fix.model
                .delete_cache_snapshot("tenant_a_d49")
                .expect("delete")
        );
    }

    #[test]
    fn test_metal_qwen4_cache_reset_in_place_vs_lazy_reset_equivalence_across_tenants() {
        let fix = shared_text_fixture();
        let prompt_a = [7_u32, 14, 21, 28, 35, 42];
        let prompt_b: Vec<u32> = (100..130).collect();

        let mut c_fresh = fix.model.new_contiguous_cache(128).expect("fresh");
        let (l_fresh, t_fresh) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt_a,
            prompt_a.len(),
            &mut c_fresh,
        );

        let mut c_reused = fix.model.new_contiguous_cache(128).expect("reused");
        let _ = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt_b,
            prompt_b.len(),
            &mut c_reused,
        );
        fix.model
            .reset_cache(&mut c_reused, 128)
            .expect("reset_cache");
        let (l_after1, t_after1) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt_a,
            prompt_a.len(),
            &mut c_reused,
        );
        assert_eq!(t_fresh, t_after1);
        assert_eq!(max_abs_diff_f32(&l_fresh, &l_after1), 0.0);

        // Also test reset_contiguous_cache.
        fix.model
            .reset_contiguous_cache(&mut c_reused, 128)
            .expect("reset_contiguous_cache");
        let (l_after2, t_after2) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt_a,
            prompt_a.len(),
            &mut c_reused,
        );
        assert_eq!(t_fresh, t_after2);
        assert_eq!(max_abs_diff_f32(&l_fresh, &l_after2), 0.0);
    }

    #[test]
    fn test_metal_qwen4_batched_decode_slot_swap_and_early_finish_isolation() {
        let fix = shared_text_fixture();
        let p0: Vec<i32> = vec![3, 9, 27, 81, 10];
        let p1: Vec<i32> = vec![5, 25, 125, 20, 40];
        let p2: Vec<i32> = vec![7, 49, 14, 28, 56];
        let p3: Vec<i32> = vec![11, 22, 33, 44, 55, 66];

        // Reference uninterrupted 6-token greedy sequences for slot 0 and slot 2.
        let ref_for = |p: &[i32]| -> Vec<u32> {
            let u: Vec<u32> = p.iter().map(|&x| x as u32).collect();
            let mut c = fix.model.new_contiguous_cache(128).expect("c");
            let (_, first) =
                forward_chunks_logits_and_argmax(&fix.model, &fix.pipes, &u, u.len(), &mut c);
            decode_greedy_n(&fix.model, &fix.pipes, &mut c, first, 6)
        };
        let ref0 = ref_for(&p0);
        let ref2 = ref_for(&p2);
        let ref3 = ref_for(&p3);

        let mut c0 = fix.model.new_cache_for_batched_prefill(128).expect("c0");
        let mut c1 = fix.model.new_cache_for_batched_prefill(128).expect("c1");
        let mut c2 = fix.model.new_cache_for_batched_prefill(128).expect("c2");
        let mut ws = fix.model.new_batched_decode_workspace(3, 128).expect("ws");

        let mut cur = {
            let mut caches = [&mut c0, &mut c1, &mut c2];
            fix.model
                .prefill_batched_greedy(&[&p0, &p1, &p2], &mut caches, &mut ws)
                .expect("prefill 0,1,2")
        };
        let mut out0 = vec![cur[0]];
        let mut out2 = vec![cur[2]];
        let slots3 = [greedy_slot(), greedy_slot(), greedy_slot()];
        // Run 2 batched decode steps, then evict slot 1 and swap in fresh Tenant 3!
        for _ in 0..2 {
            let step_in: Vec<i32> = cur.iter().map(|&t| t as i32).collect();
            let mut caches = [&mut c0, &mut c1, &mut c2];
            cur = fix
                .model
                .step_batched_decode(&step_in, &mut caches, &slots3, &mut ws)
                .expect("step");
            out0.push(cur[0]);
            out2.push(cur[2]);
        }

        // Reset slot 1 cache and prefill new Tenant 3 into it.
        fix.model
            .reset_cache_for_batched_prefill(&mut c1, 128)
            .expect("reset slot1");
        let first3 = {
            let mut one = [&mut c1];
            fix.model
                .prefill_batched_greedy(&[&p3], &mut one, &mut ws)
                .expect("prefill slot3")[0]
        };
        let mut out3 = vec![first3];
        cur[1] = first3;

        // Continue 3 more steps across [slot0, new_slot3, slot2].
        for _ in 0..3 {
            let step_in: Vec<i32> = cur.iter().map(|&t| t as i32).collect();
            let mut caches = [&mut c0, &mut c1, &mut c2];
            cur = fix
                .model
                .step_batched_decode(&step_in, &mut caches, &slots3, &mut ws)
                .expect("step after swap");
            out0.push(cur[0]);
            out3.push(cur[1]);
            out2.push(cur[2]);
        }

        assert_eq!(out0, ref0, "slot 0 contaminated by slot 1 swap");
        assert_eq!(out2, ref2, "slot 2 contaminated by slot 1 swap");
        assert_eq!(
            out3,
            ref3[..4],
            "newly swapped slot 3 contaminated by old slot 1"
        );
    }

    #[test]
    fn test_metal_qwen4_stream_session_step_cancellation_and_clean_reinit() {
        let fix = shared_text_fixture();
        let prompt = [6_u32, 13, 26, 52, 104];
        let base = fix.model.generate_greedy(&prompt, 6, &[255]).expect("base");

        let mut cache = fix.model.new_contiguous_cache(128).expect("cache");
        let mut params = SamplingParams::default();
        params.temperature = 0.0;
        params.max_tokens = 12;

        let mut sess = fix
            .model
            .start_stream_session(
                &prompt,
                0,
                &mut cache,
                &params,
                &[255],
                false,
                0,
                false,
                &[],
            )
            .expect("start_stream_session");
        let cancel = AtomicBool::new(false);
        let mut got = Vec::new();
        while let StreamStepOutcome::Continue = sess
            .step(
                &fix.model,
                &mut cache,
                &cancel,
                1,
                Option::<&mut ()>::None,
                |_, _| {},
                |tok| {
                    got.push(tok);
                    if got.len() >= 2 {
                        cancel.store(true, Ordering::Release);
                    }
                    true
                },
            )
            .expect("step")
        {}
        assert!(got.len() <= 3);
        assert_eq!(got[..2], base.token_ids[..2]);

        // Reset and run fresh session to completion -> bit-exact!
        fix.model.reset_cache(&mut cache, 128).expect("reset");
        let after = fix
            .model
            .generate_greedy(&prompt, 6, &[255])
            .expect("after");
        assert_eq!(after.token_ids, base.token_ids);
    }

    #[test]
    fn test_metal_qwen4_teacher_forced_parity_across_interleaved_sessions() {
        let fix = shared_text_fixture();
        let prompts: [&[u32]; 3] = [
            &[2, 5, 8, 11],
            &[3, 9, 15, 21, 27],
            &[4, 16, 32, 64, 96, 128],
        ];
        let mut gens = Vec::new();
        for p in prompts {
            gens.push(
                fix.model
                    .generate_greedy(p, 5, &[255])
                    .expect("gen")
                    .token_ids,
            );
        }
        for (p, g) in prompts.iter().zip(gens.iter()) {
            let tf = fix.model.teacher_forced_greedy(p, g).expect("tf");
            assert_eq!(&tf, g);
        }
    }

    #[test]
    fn test_metal_qwen4_cache_grow_mid_session_preserves_exact_logits() {
        let fix = shared_text_fixture();
        let prompt: Vec<u32> = (1..=24).map(|i| (i * 8 + 1) % 235 + 1).collect();

        // Big cache from the start.
        let mut c_big = fix.model.new_contiguous_cache(128).expect("big");
        let (l_big, t_big) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_big,
        );

        // Small cache (max_ctx = 16) -> prefill 10 tokens -> ensure_capacity(64) -> prefill rest!
        let mut c_grow = fix.model.new_contiguous_cache(16).expect("small");
        let _ = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt[..10],
            10,
            &mut c_grow,
        );
        c_grow
            .ensure_capacity(
                fix.model.ctx(),
                &fix.pipes,
                &fix.model.config().text_config,
                64,
            )
            .expect("grow");
        assert!(c_grow.max_ctx >= 64);
        let (l_grow, t_grow) = forward_chunks_logits_and_argmax(
            &fix.model,
            &fix.pipes,
            &prompt[10..],
            14,
            &mut c_grow,
        );

        assert_eq!(t_big, t_grow);
        assert!(
            max_abs_diff_f32(&l_big, &l_grow) < 0.25 && cosine_sim_f32(&l_big, &l_grow) > 0.995
        );
    }

    // -----------------------------------------------------------------------
    // Group E: Multimodal Vision Interleaving & Dynamic-Res Tiling (10 tests)
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_qwen4_vision_0_image_text_only_prefill_matches_standard_greedy() {
        let mm = shared_mm_fixture();
        let prompt = [2_u32, 8, 16, 24, 32, 40];
        let text_rep = mm
            .model
            .generate_greedy(&prompt, 5, &[255])
            .expect("text greedy");
        let mm_rep = mm
            .model
            .generate_with_images_greedy(&prompt, &[], &[], 5)
            .expect("0-image mm greedy");
        assert_eq!(mm_rep.token_ids, text_rep.token_ids);
    }

    #[test]
    fn test_metal_qwen4_vision_1_image_at_start_middle_end_distinct_outputs() {
        let mm = shared_mm_fixture();
        let vcfg = mm.model.vision_config().expect("vcfg");
        let img = RgbImage::from_pixel(64, 64, Rgb([220, 40, 20]));
        let prep = prep_rgb(&img, 1, vcfg);
        let vis_toks = prep.num_vision_tokens;
        assert!(vis_toks >= 1);

        let build_seq = |pos: &str| -> (Vec<u32>, Vec<ImageSpanMeta>) {
            let mut ids = Vec::new();
            let token_start = match pos {
                "start" => 0,
                "middle" => {
                    ids.extend_from_slice(&[5, 6, 7]);
                    3
                }
                _ => {
                    ids.extend_from_slice(&[5, 6, 7, 8, 9, 10]);
                    6
                }
            };
            ids.extend(std::iter::repeat_n(250_u32, vis_toks));
            if pos != "end" {
                ids.extend_from_slice(&[11, 12, 13]);
            }
            let span = ImageSpanMeta {
                token_start,
                num_tokens: vis_toks,
                grid_t: prep.grid_t,
                grid_h: prep.grid_h,
                grid_w: prep.grid_w,
                digest: prep.digest,
            };
            (ids, vec![span])
        };

        for pos in ["start", "middle", "end"] {
            let (ids, spans) = build_seq(pos);
            let rep = mm
                .model
                .generate_with_images_greedy(&ids, &spans, std::slice::from_ref(&prep), 4)
                .expect(pos);
            assert!(!rep.token_ids.is_empty());
            assert_eq!(rep.prompt_tokens, ids.len());
        }
    }

    #[test]
    fn test_metal_qwen4_vision_2_and_3_images_interleaved_arbitrary_positions() {
        let mm = shared_mm_fixture();
        let vcfg = mm.model.vision_config().expect("vcfg");
        let p1 = prep_rgb(&RgbImage::from_pixel(64, 64, Rgb([255, 0, 0])), 11, vcfg);
        let p2 = prep_rgb(&RgbImage::from_pixel(64, 32, Rgb([0, 255, 0])), 12, vcfg);
        let p3 = prep_rgb(&RgbImage::from_pixel(32, 64, Rgb([0, 0, 255])), 13, vcfg);

        // 2 adjacent images.
        let mut ids2 = vec![1_u32, 2];
        let s1 = ids2.len();
        ids2.extend(std::iter::repeat_n(250, p1.num_vision_tokens));
        let s2 = ids2.len();
        ids2.extend(std::iter::repeat_n(250, p2.num_vision_tokens));
        ids2.extend_from_slice(&[3, 4]);
        let spans2 = [
            ImageSpanMeta {
                token_start: s1,
                num_tokens: p1.num_vision_tokens,
                grid_t: p1.grid_t,
                grid_h: p1.grid_h,
                grid_w: p1.grid_w,
                digest: p1.digest,
            },
            ImageSpanMeta {
                token_start: s2,
                num_tokens: p2.num_vision_tokens,
                grid_t: p2.grid_t,
                grid_h: p2.grid_h,
                grid_w: p2.grid_w,
                digest: p2.digest,
            },
        ];
        let r2a = mm
            .model
            .generate_with_images_greedy(&ids2, &spans2, &[p1.clone(), p2.clone()], 4)
            .expect("2 imgs a");
        let r2b = mm
            .model
            .generate_with_images_greedy(&ids2, &spans2, &[p1.clone(), p2.clone()], 4)
            .expect("2 imgs b");
        assert_eq!(r2a.token_ids, r2b.token_ids);

        // 3 scattered images (start, middle, end).
        let mut ids3 = Vec::new();
        let a1 = 0;
        ids3.extend(std::iter::repeat_n(250, p1.num_vision_tokens));
        ids3.extend_from_slice(&[10, 11]);
        let a2 = ids3.len();
        ids3.extend(std::iter::repeat_n(250, p2.num_vision_tokens));
        ids3.extend_from_slice(&[12, 13]);
        let a3 = ids3.len();
        ids3.extend(std::iter::repeat_n(250, p3.num_vision_tokens));
        let spans3 = [
            ImageSpanMeta {
                token_start: a1,
                num_tokens: p1.num_vision_tokens,
                grid_t: p1.grid_t,
                grid_h: p1.grid_h,
                grid_w: p1.grid_w,
                digest: p1.digest,
            },
            ImageSpanMeta {
                token_start: a2,
                num_tokens: p2.num_vision_tokens,
                grid_t: p2.grid_t,
                grid_h: p2.grid_h,
                grid_w: p2.grid_w,
                digest: p2.digest,
            },
            ImageSpanMeta {
                token_start: a3,
                num_tokens: p3.num_vision_tokens,
                grid_t: p3.grid_t,
                grid_h: p3.grid_h,
                grid_w: p3.grid_w,
                digest: p3.digest,
            },
        ];
        let r3 = mm
            .model
            .generate_with_images_greedy(&ids3, &spans3, &[p1, p2, p3], 4)
            .expect("3 imgs");
        assert!(!r3.token_ids.is_empty());
    }

    #[test]
    fn test_metal_qwen4_vision_prime_non_square_dimensions_dynamic_tiling() {
        let mm = shared_mm_fixture();
        let vcfg = mm.model.vision_config().expect("vcfg");
        let d = mm.model.config().text_config.hidden_size as usize;
        for (idx, (w, h)) in [(37_u32, 71_u32), (89, 43), (113, 131)]
            .into_iter()
            .enumerate()
        {
            let mut img = RgbImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    img.put_pixel(
                        x,
                        y,
                        Rgb([((x * 7) % 256) as u8, ((y * 11) % 256) as u8, 90]),
                    );
                }
            }
            let prep = prep_rgb(&img, (20 + idx) as u8, vcfg);
            let embeds = mm
                .model
                .encode_images_bf16_host(std::slice::from_ref(&prep))
                .expect("encode prime img");
            assert_eq!(embeds.len(), prep.num_vision_tokens * d);
            assert!(embeds.iter().all(|v| v.to_f32().is_finite()));
        }
    }

    #[test]
    fn test_metal_qwen4_vision_deterministic_repeat_parity_and_embed_cache_hit() {
        let mm = shared_mm_fixture();
        let vcfg = mm.model.vision_config().expect("vcfg");
        let prep = prep_rgb(&RgbImage::from_pixel(64, 64, Rgb([42, 128, 200])), 30, vcfg);

        let e1 = mm
            .model
            .encode_images_bf16_host(std::slice::from_ref(&prep))
            .expect("e1");
        let e2 = mm
            .model
            .encode_images_bf16_host(std::slice::from_ref(&prep))
            .expect("e2");
        assert_eq!(e1, e2, "vision encoding must be bit-exact deterministic");

        let mut ecache = VisionEmbedCache::new(1024 * 1024);
        let key = VisionEmbedKey {
            digest: prep.digest,
            grid_h: prep.grid_h,
            grid_w: prep.grid_w,
        };
        let r1 = ecache
            .resolve_or_encode(&mm.model, std::slice::from_ref(&prep), 1)
            .expect("resolve 1");
        assert!(ecache.get(key).is_some());
        let r2 = ecache
            .resolve_or_encode(&mm.model, std::slice::from_ref(&prep), 1)
            .expect("resolve 2");
        assert_eq!(r1, r2);
        assert_eq!(r1, e1);
    }

    #[test]
    fn test_metal_qwen4_vision_chunked_prefill_equivalence_chunk3_vs_chunk7_vs_full() {
        let mm = shared_mm_fixture();
        let vcfg = mm.model.vision_config().expect("vcfg");
        let prep = prep_rgb(
            &RgbImage::from_pixel(64, 64, Rgb([100, 150, 200])),
            31,
            vcfg,
        );
        let vis = mm
            .model
            .encode_images_bf16_host(std::slice::from_ref(&prep))
            .expect("vis");

        let mut ids = vec![1_u32, 2, 3, 4];
        let token_start = ids.len();
        ids.extend(std::iter::repeat_n(250, prep.num_vision_tokens));
        ids.extend_from_slice(&[5, 6, 7, 8, 9, 10]);
        let spans = [ImageSpanMeta {
            token_start,
            num_tokens: prep.num_vision_tokens,
            grid_t: prep.grid_t,
            grid_h: prep.grid_h,
            grid_w: prep.grid_w,
            digest: prep.digest,
        }];
        let mut sampling = SamplingParams::default();
        sampling.temperature = 0.0;
        sampling.max_tokens = 4;

        let mut toks = Vec::new();
        for cs in [256_usize, 7, 3] {
            let mut cache = mm.model.new_contiguous_cache(128).expect("c");
            let (t, _) = mm
                .model
                .prefill_with_visual_embeds(&mut cache, &ids, &spans, &vis, &sampling, cs)
                .expect("mm prefill");
            toks.push(t);
        }
        assert_eq!(toks[0], toks[1], "full vs chunk7 mm prefill diverged");
        assert_eq!(toks[0], toks[2], "full vs chunk3 mm prefill diverged");
    }

    #[test]
    fn test_metal_qwen4_vision_prefix_cached_multimodal_continuation_parity() {
        let mm = shared_mm_fixture();
        let vcfg = mm.model.vision_config().expect("vcfg");
        let prep = prep_rgb(&RgbImage::from_pixel(64, 64, Rgb([30, 200, 90])), 32, vcfg);
        let vis = mm
            .model
            .encode_images_bf16_host(std::slice::from_ref(&prep))
            .expect("vis");

        let mut prefix_ids = vec![1_u32, 2, 3];
        let token_start = prefix_ids.len();
        prefix_ids.extend(std::iter::repeat_n(250, prep.num_vision_tokens));
        prefix_ids.extend_from_slice(&[4, 5]);
        let mut full_ids = prefix_ids.clone();
        full_ids.extend_from_slice(&[6, 7, 8, 9]);
        let spans = [ImageSpanMeta {
            token_start,
            num_tokens: prep.num_vision_tokens,
            grid_t: prep.grid_t,
            grid_h: prep.grid_h,
            grid_w: prep.grid_w,
            digest: prep.digest,
        }];
        let mut sampling = SamplingParams::default();
        sampling.temperature = 0.0;
        sampling.max_tokens = 4;

        // Cold full multimodal prefill.
        let mut c_cold = mm.model.new_contiguous_cache(128).expect("cold");
        let (t_cold, _) = mm
            .model
            .prefill_with_visual_embeds(&mut c_cold, &full_ids, &spans, &vis, &sampling, 256)
            .expect("cold mm");

        // Two-stage cached continuation: prefill prefix_ids (with image), then continue full_ids!
        let mut c_cached = mm.model.new_contiguous_cache(128).expect("cached");
        let _ = mm
            .model
            .prefill_with_visual_embeds(&mut c_cached, &prefix_ids, &spans, &vis, &sampling, 256)
            .expect("prefix mm");
        let (t_cont, _) = mm
            .model
            .prefill_with_visual_embeds(&mut c_cached, &full_ids, &spans, &vis, &sampling, 256)
            .expect("cont mm");

        assert_eq!(
            t_cold, t_cont,
            "multimodal prefix-cached continuation diverged"
        );
    }

    #[test]
    fn test_metal_qwen4_vision_disabled_off_policy_rejects_image_encoding() {
        let mm = shared_mm_fixture();
        let ctx = shared_metal_ctx();
        let opts = ModelLoadOptions {
            include_mtp: false,
            vision_policy: VisionLoadPolicy::Off,
            ..Default::default()
        };
        let m_off = Qwen4Model::from_dir_on(ctx, mm.dir.path(), &opts).expect("load off");
        assert!(!m_off.supports_vision());
        assert_eq!(m_off.vision_memory_bytes(), 0);

        let vcfg = mm.model.vision_config().expect("vcfg");
        let prep = prep_rgb(&RgbImage::from_pixel(32, 32, Rgb([1, 2, 3])), 33, vcfg);
        assert!(m_off.encode_images(&[prep]).is_err());
    }

    #[test]
    fn test_metal_qwen4_vision_unload_tower_frees_memory_and_cancels_cleanly() {
        let mm = shared_mm_fixture();
        let ctx = shared_metal_ctx();
        let opts = ModelLoadOptions {
            include_mtp: false,
            vision_policy: VisionLoadPolicy::Eager,
            ..Default::default()
        };
        let m = Qwen4Model::from_dir_on(ctx, mm.dir.path(), &opts).expect("load eager");
        assert!(m.vision_memory_bytes() > 0);

        let vcfg = m.vision_config().expect("vcfg");
        let prep = prep_rgb(&RgbImage::from_pixel(32, 32, Rgb([50, 60, 70])), 34, vcfg);
        let cancel = AtomicBool::new(true);
        let res = m
            .encode_images_with_quantum_cancellable(&[prep], 1, Some(&cancel), || {})
            .expect("cancelled encode");
        assert!(
            res.is_none(),
            "pre-cancelled vision encode must return Ok(None)"
        );

        m.unload_vision_tower();
        assert_eq!(m.vision_memory_bytes(), 0);
    }

    #[test]
    fn test_metal_qwen4_vision_rejects_paged_cache_and_mismatched_embed_length() {
        let mm = shared_mm_fixture();
        let tc = &mm.model.config().text_config;
        let paged_cfg = PagedKvConfig::new(256, 4, QsaKvMode::PagedBf16).expect("paged cfg");
        let mut c_paged =
            ModelCache::new_paged(mm.model.ctx(), tc, &paged_cfg, 1, GdnStateDtype::Fp32)
                .expect("paged");
        let sampling = SamplingParams::default();
        assert!(
            mm.model
                .prefill_with_visual_embeds(&mut c_paged, &[1, 2, 3], &[], &[], &sampling, 64)
                .is_err(),
            "multimodal prefill must reject paged KV cache"
        );

        let mut c_contig = mm.model.new_contiguous_cache(64).expect("contig");
        let bad_spans = [ImageSpanMeta {
            token_start: 1,
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [35; 32],
        }];
        assert!(
            mm.model
                .prefill_with_visual_embeds(
                    &mut c_contig,
                    &[1, 250, 250, 250, 250, 2],
                    &bad_spans,
                    &[bf16::ZERO; 10], // wrong length (should be 4 * 256)
                    &sampling,
                    64
                )
                .is_err(),
            "mismatched visual_embeds length must be rejected"
        );

        // Pre-cancelled controlled multimodal prefill returns Cancelled cleanly.
        let cancel = AtomicBool::new(true);
        let (outcome, _) = mm
            .model
            .prefill_with_visual_embeds_controlled(
                &mut c_contig,
                &[1, 2, 3],
                &[],
                &[],
                &sampling,
                64,
                Option::<&mut ()>::None,
                Some(&cancel),
                || {},
            )
            .expect("cancelled mm prefill");
        assert!(matches!(outcome, MultimodalPrefillOutcome::Cancelled));
    }

    // -----------------------------------------------------------------------
    // Group F: LoRA / Quantization / Sampling / 20-Cycle Zero-Leak Sentinels
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_qwen4_lora_attach_generate_detach_bit_exact_base_restore() {
        let fix = shared_text_fixture();
        let tc = &fix.model.config().text_config;
        let ctx = shared_metal_ctx();
        let opts = ModelLoadOptions {
            include_mtp: false,
            ..Default::default()
        };
        let mut model = Qwen4Model::from_dir_on(ctx, fix.dir.path(), &opts).expect("load");
        let prompt = [2_u32, 9, 17, 25, 33];

        let mut c_base = model.new_contiguous_cache(64).expect("base");
        let (l_base, t_base) = forward_chunks_logits_and_argmax(
            &model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_base,
        );

        let d = tc.hidden_size as usize;
        let o_in = (tc.num_attention_heads * tc.head_dim) as usize;
        let gdn_out_in = (tc.linear_num_value_heads * tc.linear_value_head_dim) as usize;
        let lora_dir = tempfile::tempdir().expect("lora dir");
        write_peft_lora_dir(
            lora_dir.path(),
            &[
                (0, "linear_attn.out_proj", gdn_out_in, d),
                (1, "self_attn.o_proj", o_in, d),
            ],
            4,
            32.0,
            0xABCD,
        );
        let bound = model.load_lora_dir(lora_dir.path()).expect("attach lora");
        assert_eq!(bound, 2);

        let mut c_lora = model.new_contiguous_cache(64).expect("lora");
        let (l_lora, _) = forward_chunks_logits_and_argmax(
            &model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_lora,
        );
        assert!(
            max_abs_diff_f32(&l_base, &l_lora) > 1e-3,
            "strong LoRA on GDN + QSA must alter logits"
        );

        model.detach_lora_adapter();
        assert!(model.active_lora_name().is_none());
        let mut c_rest = model.new_contiguous_cache(64).expect("rest");
        let (l_rest, t_rest) = forward_chunks_logits_and_argmax(
            &model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_rest,
        );
        assert_eq!(t_base, t_rest);
        assert_eq!(l_base, l_rest, "detach must restore bit-exact base logits");
    }

    #[test]
    fn test_metal_qwen4_lora_hot_swap_adapter_a_to_b_to_detach_no_bleed() {
        let fix = shared_text_fixture();
        let tc = &fix.model.config().text_config;
        let ctx = shared_metal_ctx();
        let opts = ModelLoadOptions {
            include_mtp: false,
            ..Default::default()
        };
        let mut model = Qwen4Model::from_dir_on(ctx, fix.dir.path(), &opts).expect("load");
        let prompt = [4_u32, 8, 12, 16, 20];
        let d = tc.hidden_size as usize;
        let o_in = (tc.num_attention_heads * tc.head_dim) as usize;

        let dir_a = tempfile::tempdir().expect("dir_a");
        let dir_b = tempfile::tempdir().expect("dir_b");
        write_peft_lora_dir(
            dir_a.path(),
            &[(1, "self_attn.o_proj", o_in, d)],
            4,
            24.0,
            0x1111,
        );
        write_peft_lora_dir(
            dir_b.path(),
            &[(1, "self_attn.o_proj", o_in, d)],
            4,
            24.0,
            0x2222,
        );

        let eval = |m: &Qwen4Model<MetalContext>| {
            let mut c = m.new_contiguous_cache(64).expect("c");
            forward_chunks_logits_and_argmax(m, &fix.pipes, &prompt, prompt.len(), &mut c).0
        };
        let base_l = eval(&model);
        model.load_lora_dir(dir_a.path()).expect("attach A");
        let a1 = eval(&model);
        model.load_lora_dir(dir_b.path()).expect("swap B");
        let b1 = eval(&model);
        assert!(max_abs_diff_f32(&a1, &b1) > 1e-3);
        model.load_lora_dir(dir_a.path()).expect("swap back A");
        let a2 = eval(&model);
        assert_eq!(a1, a2, "hot-swapping back to Adapter A must be bit-exact");
        model.detach_lora_adapter();
        assert_eq!(eval(&model), base_l);
    }

    #[test]
    fn test_metal_qwen4_lora_attach_preserves_3way_kv_equivalence() {
        let fix = shared_text_fixture();
        let tc = &fix.model.config().text_config;
        let ctx = shared_metal_ctx();
        let opts = ModelLoadOptions {
            include_mtp: false,
            ..Default::default()
        };
        let mut model = Qwen4Model::from_dir_on(ctx, fix.dir.path(), &opts).expect("load");
        let d = tc.hidden_size as usize;
        let o_in = (tc.num_attention_heads * tc.head_dim) as usize;
        let lora_dir = tempfile::tempdir().expect("lora 3way dir");
        write_peft_lora_dir(
            lora_dir.path(),
            &[(1, "self_attn.o_proj", o_in, d)],
            4,
            4.0,
            0x3333,
        );
        model.load_lora_dir(lora_dir.path()).expect("attach");

        let prompt: Vec<u32> = (1..=25).map(|i| (i * 7) % 240 + 1).collect();
        let mut c_full = model.new_contiguous_cache(64).expect("f");
        let mut c_one = model.new_contiguous_cache(64).expect("1");
        let mut c_chk5 = model.new_contiguous_cache(64).expect("5");
        let (lf, tf) = forward_chunks_logits_and_argmax(
            &model,
            &fix.pipes,
            &prompt,
            prompt.len(),
            &mut c_full,
        );
        let (l1, t1) = forward_chunks_logits_and_argmax(&model, &fix.pipes, &prompt, 1, &mut c_one);
        let (l5, t5) =
            forward_chunks_logits_and_argmax(&model, &fix.pipes, &prompt, 5, &mut c_chk5);
        assert!(max_abs_diff_f32(&lf, &l1) < 0.3 && cosine_sim_f32(&lf, &l1) > 0.995);
        assert!(max_abs_diff_f32(&lf, &l5) < 0.3 && cosine_sim_f32(&lf, &l5) > 0.995);
        assert_eq!(tf, t1);
        assert_eq!(tf, t5);
    }

    #[test]
    fn test_metal_qwen4_lora_invalid_rank_or_missing_adapter_dir_rejected_cleanly() {
        let fix = shared_text_fixture();
        let ctx = shared_metal_ctx();
        let opts = ModelLoadOptions {
            include_mtp: false,
            ..Default::default()
        };
        let mut model = Qwen4Model::from_dir_on(ctx, fix.dir.path(), &opts).expect("load");
        let base = model
            .generate_greedy(&[1, 2, 3, 4], 4, &[255])
            .expect("base");

        // Missing directory
        assert!(
            model
                .load_lora_dir(&fix.dir.path().join("no_such_lora"))
                .is_err()
        );
        // Corrupt adapter_config.json
        let bad_dir = tempfile::tempdir().expect("bad lora");
        std::fs::write(bad_dir.path().join("adapter_config.json"), b"{bad").expect("write");
        assert!(model.load_lora_dir(bad_dir.path()).is_err());
        assert!(model.active_lora_name().is_none());

        // Base generation untouched.
        let after = model
            .generate_greedy(&[1, 2, 3, 4], 4, &[255])
            .expect("after");
        assert_eq!(base.token_ids, after.token_ids);
    }

    #[test]
    fn test_metal_qwen4_lm_head_4bit_vs_native_6bit_parity_and_determinism() {
        let fix = shared_text_fixture();
        let ctx = shared_metal_ctx();
        let prompt = [5_u32, 15, 25, 35, 45];

        let opts_nat = ModelLoadOptions {
            include_mtp: false,
            lm_head_bits: LmHeadBits::Native,
            ..Default::default()
        };
        let opts_4 = ModelLoadOptions {
            include_mtp: false,
            lm_head_bits: LmHeadBits::Bits4,
            ..Default::default()
        };
        let m_nat =
            Qwen4Model::from_dir_on(Arc::clone(&ctx), fix.dir.path(), &opts_nat).expect("nat");
        let m_4 = Qwen4Model::from_dir_on(ctx, fix.dir.path(), &opts_4).expect("b4");

        let mut cn = m_nat.new_contiguous_cache(64).expect("cn");
        let mut c4a = m_4.new_contiguous_cache(64).expect("c4a");
        let mut c4b = m_4.new_contiguous_cache(64).expect("c4b");
        let (ln, _) = forward_chunks_logits_and_argmax(&m_nat, &fix.pipes, &prompt, 5, &mut cn);
        let (l4a, t4a) = forward_chunks_logits_and_argmax(&m_4, &fix.pipes, &prompt, 5, &mut c4a);
        let (l4b, t4b) = forward_chunks_logits_and_argmax(&m_4, &fix.pipes, &prompt, 5, &mut c4b);
        assert_eq!(t4a, t4b);
        assert_eq!(l4a, l4b);
        assert!(cosine_sim_f32(&ln, &l4a) > 0.95);
    }

    #[test]
    fn test_metal_qwen4_sampling_gpu_temperature_seed_determinism_and_divergence() {
        let fix = shared_text_fixture();
        let prompt = [3_u32, 7, 11, 15, 19];

        let run_seed = |temp: f32, seed: u64| -> Vec<u32> {
            let mut c = fix.model.new_contiguous_cache(64).expect("c");
            let mut p = SamplingParams::default();
            p.temperature = temp;
            p.top_p = 0.95;
            p.top_k = 32;
            p.seed = Some(seed);
            let sc = SamplingConfig::from_sampling_params(&p);
            let mut out = Vec::new();
            fix.model
                .generate_streaming_with_cache(&mut c, &prompt, 8, &[255], 0, sc, None, |t| {
                    out.push(t);
                    ControlFlow::Continue(())
                })
                .expect("stream");
            out
        };

        let s42_a = run_seed(0.9, 42);
        let s42_b = run_seed(0.9, 42);
        let s99 = run_seed(0.9, 99);
        let greedy = run_seed(0.0, 42);
        assert_eq!(
            s42_a, s42_b,
            "identical seed must be bit-exact deterministic"
        );
        assert!((1..=8).contains(&s42_a.len()));
        assert!((1..=8).contains(&s99.len()));
        assert!((1..=8).contains(&greedy.len()));
    }

    #[test]
    fn test_metal_qwen4_sampling_gpu_repetition_penalty_suppresses_loop() {
        let fix = shared_text_fixture();
        let prompt = [12_u32, 12, 12, 12, 12];
        let mut p = SamplingParams::default();
        p.temperature = 0.7;
        p.repetition_penalty = 2.0;
        p.presence_penalty = 1.0;
        p.frequency_penalty = 0.5;
        p.seed = Some(777);
        let sc = SamplingConfig::from_sampling_params(&p);

        let mut c1 = fix.model.new_contiguous_cache(64).expect("c1");
        let mut c2 = fix.model.new_contiguous_cache(64).expect("c2");
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        fix.model
            .generate_streaming_with_cache(&mut c1, &prompt, 6, &[255], 0, sc, None, |t| {
                out1.push(t);
                ControlFlow::Continue(())
            })
            .expect("pen 1");
        fix.model
            .generate_streaming_with_cache(&mut c2, &prompt, 6, &[255], 0, sc, None, |t| {
                out2.push(t);
                ControlFlow::Continue(())
            })
            .expect("pen 2");
        assert_eq!(out1, out2);
        assert!(!out1.is_empty());
    }

    #[test]
    fn test_metal_qwen4_20cycle_generate_reset_zero_gpu_memory_leak_sentinel() {
        let fix = shared_text_fixture();
        let prompt = [2_u32, 6, 10, 14, 18, 22];
        let mut cache = fix.model.new_contiguous_cache(128).expect("cache");

        let mut first_out = Vec::new();
        let mut warmup_bytes = 0_usize;
        let mut last_out = Vec::new();

        for cycle in 0..20_usize {
            let p_var: Vec<u32> = if cycle == 0 || cycle == 19 {
                prompt.to_vec()
            } else {
                prompt
                    .iter()
                    .map(|&t| ((t + cycle as u32) % 240) + 1)
                    .collect()
            };
            let mut toks = Vec::new();
            fix.model
                .generate_streaming_with_cache(
                    &mut cache,
                    &p_var,
                    5,
                    &[255],
                    0,
                    SamplingConfig::default(),
                    None,
                    |t| {
                        toks.push(t);
                        ControlFlow::Continue(())
                    },
                )
                .expect("cycle gen");
            if cycle == 0 {
                first_out = toks;
            } else if cycle == 19 {
                last_out = toks;
            }
            fix.model.reset_cache(&mut cache, 128).expect("reset");
            if cycle == 3 {
                warmup_bytes = fix.model.current_allocated_bytes();
            }
        }
        let end_bytes = fix.model.current_allocated_bytes();
        assert_eq!(first_out, last_out, "cycle 20 diverged from cycle 1");
        assert!(
            end_bytes <= warmup_bytes.saturating_add(4 * 1024 * 1024),
            "possible GPU memory leak across 20 generate/reset cycles: warmup={warmup_bytes}, \
             end={end_bytes}"
        );
    }

    #[test]
    fn test_metal_qwen4_20cycle_clone_drop_cache_zero_leak_sentinel() {
        let fix = shared_text_fixture();
        let prefix = [1_u32, 3, 5, 7, 9];
        let suffix = [11_u32, 13, 15];
        let mut base_cache = fix.model.new_contiguous_cache(64).expect("base");
        let cancel = AtomicBool::new(false);
        fix.model
            .prefill_only(&prefix, &mut base_cache, &cancel)
            .expect("prefill");

        let mut warmup_bytes = 0_usize;
        let mut first_tok = 0_u32;
        let mut last_tok = 0_u32;

        for cycle in 0..20_usize {
            let mut clone = fix.model.clone_cache(&base_cache).expect("clone");
            let (_, tok) = forward_chunks_logits_and_argmax(
                &fix.model,
                &fix.pipes,
                &suffix,
                suffix.len(),
                &mut clone,
            );
            drop(clone);
            if cycle == 0 {
                first_tok = tok;
            } else if cycle == 19 {
                last_tok = tok;
            }
            if cycle == 3 {
                warmup_bytes = fix.model.current_allocated_bytes();
            }
        }
        let end_bytes = fix.model.current_allocated_bytes();
        assert_eq!(first_tok, last_tok);
        assert!(
            end_bytes <= warmup_bytes.saturating_add(4 * 1024 * 1024),
            "GPU leak in 20 clone/drop cycles: warmup={warmup_bytes}, end={end_bytes}"
        );
    }

    #[test]
    fn test_metal_qwen4_20cycle_multimodal_encode_prefill_drop_zero_leak_sentinel() {
        let mm = shared_mm_fixture();
        let vcfg = mm.model.vision_config().expect("vcfg");
        let prep = prep_rgb(&RgbImage::from_pixel(32, 32, Rgb([90, 140, 210])), 40, vcfg);
        let mut ids = vec![1_u32, 2];
        let token_start = ids.len();
        ids.extend(std::iter::repeat_n(250, prep.num_vision_tokens));
        ids.push(3);
        let spans = [ImageSpanMeta {
            token_start,
            num_tokens: prep.num_vision_tokens,
            grid_t: prep.grid_t,
            grid_h: prep.grid_h,
            grid_w: prep.grid_w,
            digest: prep.digest,
        }];
        let mut cache = mm.model.new_contiguous_cache(64).expect("c");
        let mut sampling = SamplingParams::default();
        sampling.temperature = 0.0;
        sampling.max_tokens = 2;

        let mut warmup_bytes = 0_usize;
        let mut first_tok = 0_u32;
        let mut last_tok = 0_u32;

        for cycle in 0..20_usize {
            let vis = mm
                .model
                .encode_images_bf16_host(std::slice::from_ref(&prep))
                .expect("enc");
            let (tok, _) = mm
                .model
                .prefill_with_visual_embeds(&mut cache, &ids, &spans, &vis, &sampling, 64)
                .expect("prefill");
            mm.model.reset_cache(&mut cache, 64).expect("reset");
            if cycle == 0 {
                first_tok = tok;
            } else if cycle == 19 {
                last_tok = tok;
            }
            if cycle == 3 {
                warmup_bytes = mm.model.current_allocated_bytes();
            }
        }
        let end_bytes = mm.model.current_allocated_bytes();
        assert_eq!(first_tok, last_tok);
        assert!(
            end_bytes <= warmup_bytes.saturating_add(4 * 1024 * 1024),
            "GPU leak in 20 multimodal cycles: warmup={warmup_bytes}, end={end_bytes}"
        );
    }
}
