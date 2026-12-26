//! Adversarial E2E test suite for `qwen4-rs-core` (`clade:VP-50` Domain D50).
//!
//! Strictly orthogonal to `qwen4_core_e2e.rs`: targets boundary exploitation, Unicode confusable /
//! bidi / control-char rejection, IEEE-754 `-0.0` / subnormal / NaN-payload / epsilon edges,
//! exact multi-byte UTF-8 byte-length limits, IPv4-mapped IPv6 fail-closed bind validation,
//! constant-time key verification edge cases, YAML/JSON serde fuzzing, profile precedence over
//! all 5 individual overrides, alias bracket-injection routing, and concurrent `StateId`
//! collision-freedom. Zero network calls, deterministic, fast.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::{
    collections::{HashMap, HashSet},
    error::Error as StdError,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::PathBuf,
    str::FromStr,
    thread,
};

use secrecy::SecretString;
use serde_json::json;
use tensa_qwen4::core::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, CoreError, DenseBits, FinishReason,
    ImageAttachment, ImageDetail, ImageSpanMeta, LmHeadBits, MAX_GENERATION_TOKENS,
    MAX_IMAGE_BYTES, MAX_STATE_ID_BYTES, MAX_STOP_SEQUENCE_BYTES, MAX_STOP_SEQUENCES,
    MultimodalChatMessage, MultimodalPart, PagedKvPolicy, PleBits, ReasoningEffort,
    ResponseConstraint, RuntimeProfile, SamplingParams, ServerConfig, StateId, ToolCall,
    ToolDefinition, VirtualModelAlias, VisionLoadPolicy, VocabFilter, default_aliases,
};

fn valid_server_config() -> ServerConfig {
    let mut cfg = ServerConfig::default();
    cfg.model_dir = PathBuf::from("/models/qwen4-35b-a3b");
    cfg
}

fn assert_validation_field<T: std::fmt::Debug>(
    res: tensa_qwen4::core::Result<T>,
    expected_field: &str,
) {
    match res {
        Err(CoreError::Validation { field, .. }) => {
            assert_eq!(
                field, expected_field,
                "unexpected validation field: got `{field}`, expected `{expected_field}`"
            );
        }
        other => panic!("expected CoreError::Validation for `{expected_field}`, got {other:?}"),
    }
}

#[test]
fn test_adv_state_id_unicode_confusables_control_chars_and_bidi_rejection() {
    let hostile_ids = [
        // Cyrillic homoglyph 'а' (U+0430) looks identical to ASCII 'a'
        "st_\u{0430}bc",
        // Fullwidth ASCII 'Ａ' (U+FF21)
        "st_\u{FF21}BC",
        // RTL override and bidi isolates
        "st_\u{202E}abc\u{202C}",
        "st_\u{2066}abc\u{2069}",
        // Zero-width joiner / non-joiner / BOM
        "st_\u{200D}123",
        "st_\u{200C}123",
        "\u{FEFF}st_123",
        // C0 / DEL / whitespace control characters
        "st_\x01abc",
        "st_\x1B[31m",
        "st_\x7F",
        "st_abc\n",
        "st_abc\r\n",
        "st_abc\t",
        // URL percent-encoded traversal and shell metacharacters
        "%2e%2e",
        "st_a;rm",
        "st_a|cat",
        "st_a$HOME",
        "st_a`id`",
    ];

    for bad in hostile_ids {
        assert_validation_field(StateId::parse(bad), "state_id");
        assert_validation_field(StateId::from_str(bad), "state_id");
        assert_validation_field(StateId::try_from(bad.to_owned()), "state_id");
        let encoded = serde_json::to_string(bad).expect("json string");
        assert!(
            serde_json::from_str::<StateId>(&encoded).is_err(),
            "serde accepted hostile StateId {bad:?}"
        );
    }

    // Exact 64-byte all-boundary charset succeeds; 65-byte fails.
    let exact_64 = "Az09_-".repeat(10) + "aB9_";
    assert_eq!(exact_64.len(), MAX_STATE_ID_BYTES);
    assert_eq!(
        StateId::parse(&exact_64).expect("64 bytes").as_str(),
        exact_64
    );
    assert_validation_field(StateId::parse(format!("{exact_64}z")), "state_id");
}

#[test]
fn test_adv_state_id_hash_eq_and_concurrent_generation_collision_freedom() {
    let handles: Vec<_> = (0..16)
        .map(|_| {
            thread::spawn(|| {
                (0..64)
                    .map(|_| StateId::generate())
                    .collect::<Vec<StateId>>()
            })
        })
        .collect();

    let mut all = HashSet::with_capacity(1024);
    let mut map = HashMap::with_capacity(1024);
    for (tid, h) in handles.into_iter().enumerate() {
        let ids = h.join().expect("thread join");
        for (i, id) in ids.into_iter().enumerate() {
            let s = id.as_str();
            assert!(s.starts_with("st_"));
            assert_eq!(s.len(), 35);
            assert!(
                s[3..]
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "expected lowercase hex uuid suffix, got {s}"
            );
            assert!(all.insert(id.clone()), "collision across threads: {s}");
            map.insert(id.clone(), (tid, i));
            assert_eq!(
                map.get(&StateId::parse(s).expect("reparse")),
                Some(&(tid, i))
            );
        }
    }
    assert_eq!(all.len(), 1024);
}

#[test]
fn test_adv_sampling_params_negative_zero_subnormals_and_epsilon_penalty_boundary() {
    // IEEE-754 `-0.0` temperature is valid and still greedy.
    let mut neg_zero = SamplingParams::default();
    neg_zero.temperature = -0.0_f32;
    neg_zero.min_p = -0.0_f32;
    neg_zero.presence_penalty = -0.0_f32;
    neg_zero.frequency_penalty = -0.0_f32;
    assert!(neg_zero.validate().is_ok());
    assert!(!neg_zero.has_penalties());
    assert!(neg_zero.is_greedy());

    // Smallest positive subnormal temperature disables greedy while staying valid.
    let subnormal = f32::from_bits(1);
    assert!(subnormal > 0.0 && subnormal.is_subnormal());
    let mut sub_temp = SamplingParams::default();
    sub_temp.temperature = subnormal;
    sub_temp.top_p = subnormal;
    sub_temp.min_p = subnormal;
    assert!(sub_temp.validate().is_ok());
    assert!(!sub_temp.is_greedy());

    // Exact `f32::EPSILON` penalty boundary check in `has_penalties()`.
    let mut below_eps = SamplingParams::default();
    below_eps.presence_penalty = f32::EPSILON * 0.5;
    below_eps.frequency_penalty = -f32::EPSILON * 0.5;
    assert!(!below_eps.has_penalties());
    assert!(below_eps.is_greedy());

    let mut at_eps = SamplingParams::default();
    at_eps.presence_penalty = f32::EPSILON;
    assert!(at_eps.has_penalties());
    assert!(!at_eps.is_greedy());

    let mut rep_eps = SamplingParams::default();
    rep_eps.repetition_penalty = 1.0 + f32::EPSILON;
    assert!(rep_eps.has_penalties());
    assert!(!rep_eps.is_greedy());
}

#[test]
fn test_adv_sampling_params_signaling_and_quiet_nan_neg_inf_all_float_fields() {
    let weird_floats = [
        f32::from_bits(0x7FC0_0001), // quiet NaN with payload
        f32::from_bits(0xFFC0_0042), // negative quiet NaN with payload
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];

    for bad in weird_floats {
        let mut p = SamplingParams::default();
        p.temperature = bad;
        assert_validation_field(p.validate(), "temperature");

        let mut p = SamplingParams::default();
        p.top_p = bad;
        assert_validation_field(p.validate(), "top_p");

        let mut p = SamplingParams::default();
        p.min_p = bad;
        assert_validation_field(p.validate(), "min_p");

        let mut p = SamplingParams::default();
        p.repetition_penalty = bad;
        assert_validation_field(p.validate(), "repetition_penalty");

        let mut p = SamplingParams::default();
        p.presence_penalty = bad;
        assert_validation_field(p.validate(), "presence_penalty");

        let mut p = SamplingParams::default();
        p.frequency_penalty = bad;
        assert_validation_field(p.validate(), "frequency_penalty");
    }
}

#[test]
fn test_adv_sampling_params_stop_sequences_multibyte_utf8_exact_64_byte_boundary() {
    // 2-byte UTF-8: 32 * 2 = 64 ok, 33 * 2 = 66 err.
    let mut p = SamplingParams::default();
    p.stop_sequences = vec!["é".repeat(32)];
    assert_eq!(p.stop_sequences[0].len(), MAX_STOP_SEQUENCE_BYTES);
    assert!(p.validate().is_ok());
    p.stop_sequences = vec!["é".repeat(33)];
    assert_validation_field(p.validate(), "stop");

    // 3-byte UTF-8: 21 * 3 + 1 = 64 ok, 21 * 3 + 2 = 65 err.
    p.stop_sequences = vec![format!("{}a", "中".repeat(21))];
    assert_eq!(p.stop_sequences[0].len(), MAX_STOP_SEQUENCE_BYTES);
    assert!(p.validate().is_ok());
    p.stop_sequences = vec![format!("{}ab", "中".repeat(21))];
    assert_validation_field(p.validate(), "stop");

    // 4-byte UTF-8: 16 * 4 = 64 ok, 17 * 4 = 68 err.
    p.stop_sequences = vec!["🚀".repeat(16)];
    assert_eq!(p.stop_sequences[0].len(), MAX_STOP_SEQUENCE_BYTES);
    assert!(p.validate().is_ok());
    p.stop_sequences = vec!["🚀".repeat(17)];
    assert_validation_field(p.validate(), "stop");

    // 7 valid + 1 invalid at final slot (index 7) still rejected.
    let mut mixed: Vec<String> = (0..MAX_STOP_SEQUENCES - 1)
        .map(|i| format!("ok_{i}"))
        .collect();
    mixed.push(String::new());
    p.stop_sequences = mixed;
    assert_validation_field(p.validate(), "stop");

    // Duplicates and NUL bytes within byte cap are permitted by byte-length validation.
    p.stop_sequences = vec!["\0".to_owned(), "dup".to_owned(), "dup".to_owned()];
    assert!(p.validate().is_ok());
}

#[test]
fn test_adv_sampling_params_serde_malformed_types_and_seed_u64_max() {
    let mut extreme = SamplingParams::default();
    extreme.seed = Some(u64::MAX);
    extreme.top_k = usize::MAX;
    extreme.max_tokens = MAX_GENERATION_TOKENS;
    assert!(extreme.validate().is_ok());

    let serialized = serde_json::to_string(&extreme).expect("serialize extreme");
    let back: SamplingParams = serde_json::from_str(&serialized).expect("deserialize extreme");
    assert_eq!(back.seed, Some(u64::MAX));
    assert_eq!(back.top_k, usize::MAX);

    let zero_seed: SamplingParams = serde_json::from_value(json!({"seed": 0})).expect("seed zero");
    assert_eq!(zero_seed.seed, Some(0));
    assert_eq!(
        serde_json::to_value(&zero_seed).expect("ser")["seed"],
        json!(0)
    );

    for bad_json in [
        r#"{"temperature": "hot"}"#,
        r#"{"maxTokens": -1}"#,
        r#"{"topP": null}"#,
        r#"{"stopSequences": "STOP"}"#,
        r#"{"seed": -1}"#,
        r#"{"topK": -5}"#,
        r#"{"temperature": 0.5"#,
    ] {
        assert!(
            serde_json::from_str::<SamplingParams>(bad_json).is_err(),
            "malformed JSON unexpectedly accepted: {bad_json}"
        );
    }
}

#[test]
fn test_adv_sampling_params_validation_priority_order_determinism() {
    let mut p = SamplingParams::default();
    p.temperature = 9.0;
    p.top_p = 0.0;
    p.top_k = 0;
    p.min_p = -1.0;
    p.repetition_penalty = 0.1;
    p.presence_penalty = 5.0;
    p.frequency_penalty = -5.0;
    p.seed = None;
    p.max_tokens = 0;
    p.stop_sequences = vec![String::new(); MAX_STOP_SEQUENCES + 1];

    assert_validation_field(p.validate(), "temperature");
    p.temperature = 0.5;
    assert_validation_field(p.validate(), "top_p");
    p.top_p = 0.9;
    assert_validation_field(p.validate(), "min_p");
    p.min_p = 0.05;
    assert_validation_field(p.validate(), "repetition_penalty");
    p.repetition_penalty = 1.1;
    assert_validation_field(p.validate(), "presence_penalty");
    p.presence_penalty = 0.0;
    assert_validation_field(p.validate(), "frequency_penalty");
    p.frequency_penalty = 0.0;
    assert_validation_field(p.validate(), "max_tokens");
    p.max_tokens = 1;
    assert_validation_field(p.validate(), "stop");
    p.stop_sequences.truncate(MAX_STOP_SEQUENCES);
    assert_validation_field(p.validate(), "stop");
    p.stop_sequences = vec!["END".to_owned()];
    assert!(p.validate().is_ok());
}

#[test]
fn test_adv_reasoning_effort_serde_fuzzing_case_whitespace_and_non_strings() {
    let bad_values = [
        json!(0),
        json!(1),
        json!(false),
        json!(true),
        json!(null),
        json!(" off "),
        json!("Off"),
        json!("None"),
        json!("Minimal"),
        json!("Medium"),
        json!("XHigh"),
        json!("x-high"),
        json!([]),
        json!({}),
    ];
    for val in bad_values {
        assert!(
            serde_json::from_value::<ReasoningEffort>(val.clone()).is_err(),
            "ReasoningEffort accepted invalid JSON {val}"
        );
    }
}

#[test]
fn test_adv_quant_enums_whitespace_unicode_null_and_extreme_strings_rejection() {
    // Leading/trailing ASCII whitespace is accepted by `FromStr::trim()`.
    assert_eq!(
        "\r\n\t bits6 \t\n".parse::<DenseBits>().expect("trim"),
        DenseBits::Bits6
    );
    assert_eq!(
        "  Q4\r\n".parse::<LmHeadBits>().expect("trim"),
        LmHeadBits::Bits4
    );
    assert_eq!("\t3\n".parse::<PleBits>().expect("trim"), PleBits::Bits3);
    assert_eq!(
        "  CJK-EN  ".parse::<VocabFilter>().expect("trim"),
        VocabFilter::ZhEn
    );
    assert_eq!(
        "  ON-DEMAND ".parse::<VisionLoadPolicy>().expect("trim"),
        VisionLoadPolicy::Lazy
    );
    assert_eq!(
        "  LOW-MEM ".parse::<RuntimeProfile>().expect("trim"),
        RuntimeProfile::Compact
    );
    assert_eq!(
        "   ".parse::<ImageDetail>().expect("blank -> auto"),
        ImageDetail::Auto
    );
    assert_eq!(
        "\tNVME\n".parse::<PagedKvPolicy>().expect("trim"),
        PagedKvPolicy::On
    );

    let junk = "x".repeat(4096);
    let hostile = [
        "\0",
        "4\0",
        "４",
        "６",
        "-4",
        "4.0",
        "native extra",
        junk.as_str(),
    ];
    for s in hostile {
        assert_validation_field(s.parse::<DenseBits>(), "dense_bits");
        assert_validation_field(s.parse::<LmHeadBits>(), "lm_head_bits");
        assert_validation_field(s.parse::<PleBits>(), "ple_bits");
        assert_validation_field(s.parse::<VocabFilter>(), "vocab_filter");
        assert_validation_field(s.parse::<VisionLoadPolicy>(), "vision_policy");
        assert_validation_field(s.parse::<RuntimeProfile>(), "profile");
        assert_validation_field(s.parse::<ImageDetail>(), "detail");
        assert_validation_field(s.parse::<PagedKvPolicy>(), "qwen4_paged_kv");
    }
}

#[test]
fn test_adv_quant_enums_serde_strict_casing_vs_from_str_aliases() {
    // Derived serde enums only accept canonical variants, NOT FromStr convenience aliases.
    assert!(serde_json::from_value::<DenseBits>(json!("q6")).is_err());
    assert!(serde_json::from_value::<DenseBits>(json!("6")).is_err());
    assert_eq!(
        serde_json::from_value::<DenseBits>(json!("bits6")).expect("canonical"),
        DenseBits::Bits6
    );

    assert!(serde_json::from_value::<LmHeadBits>(json!("q4")).is_err());
    assert!(serde_json::from_value::<PleBits>(json!("q3")).is_err());
    assert!(serde_json::from_value::<VocabFilter>(json!("zhen")).is_err());
    assert!(serde_json::from_value::<VisionLoadPolicy>(json!("on-demand")).is_err());
    assert!(serde_json::from_value::<RuntimeProfile>(json!("36gb")).is_err());
    assert!(serde_json::from_value::<ImageDetail>(json!("")).is_err());

    // Conversely, `PagedKvPolicy` uses a custom Visitor delegating strings to `FromStr`.
    assert_eq!(
        serde_json::from_value::<PagedKvPolicy>(json!("NVME")).expect("custom visitor"),
        PagedKvPolicy::On
    );
    assert_eq!(
        serde_json::from_value::<PagedKvPolicy>(json!(" disabled ")).expect("custom visitor"),
        PagedKvPolicy::Off
    );
}

#[test]
fn test_adv_paged_kv_policy_serde_visitor_all_json_value_types() {
    assert_eq!(
        serde_json::from_value::<PagedKvPolicy>(json!(true)).expect("true"),
        PagedKvPolicy::On
    );
    assert_eq!(
        serde_json::from_value::<PagedKvPolicy>(json!(false)).expect("false"),
        PagedKvPolicy::Off
    );
    assert_eq!(
        serde_json::from_value::<PagedKvPolicy>(json!("  Auto  ")).expect("auto"),
        PagedKvPolicy::Auto
    );
    for bad in [
        json!(0),
        json!(1),
        json!(-1),
        json!(1.0),
        json!(null),
        json!([]),
        json!({"policy": "on"}),
        json!(""),
        json!("trueish"),
    ] {
        assert!(
            serde_json::from_value::<PagedKvPolicy>(bad.clone()).is_err(),
            "PagedKvPolicy accepted invalid JSON {bad}"
        );
    }
}

#[test]
fn test_adv_image_detail_pixel_budget_extreme_overrides_and_usize_max() {
    let low = ImageDetail::Low.pixel_budget(None);
    let auto = ImageDetail::Auto.pixel_budget(None);
    let high = ImageDetail::High.pixel_budget(None);
    assert!(low.0 == auto.0 && auto.0 == high.0 && low.0 == 65_536);
    assert!(low.1 < auto.1 && auto.1 < high.1);

    for detail in [ImageDetail::Low, ImageDetail::Auto, ImageDetail::High] {
        let default_budget = detail.pixel_budget(None);
        for below_min in [0_usize, 1, 1024, 65_535] {
            assert_eq!(detail.pixel_budget(Some(below_min)), default_budget);
        }
        for valid_ov in [65_536_usize, 65_537, 4_000_000, usize::MAX] {
            let (min_px, max_px) = detail.pixel_budget(Some(valid_ov));
            assert_eq!(min_px, 65_536);
            assert_eq!(max_px, valid_ov);
            assert!(min_px <= max_px);
        }
    }
}

#[test]
fn test_adv_image_attachment_whitespace_padding_and_exact_b64_limit_attack() {
    let max_b64_bytes = MAX_IMAGE_BYTES.div_ceil(3) * 4 + 128;

    // Leading/trailing whitespace is trimmed before measuring length.
    let padded_at_limit = ImageAttachment {
        data: format!(
            "{}{}{}",
            " ".repeat(512),
            "A".repeat(max_b64_bytes),
            "\n\t".repeat(128)
        ),
        detail: ImageDetail::Auto,
    };
    assert!(padded_at_limit.validate().is_ok());

    // Data URI prefix + exact remaining payload fits; 1 byte over fails.
    let prefix = "data:image/webp;base64,";
    let exact_uri = ImageAttachment {
        data: format!("{prefix}{}", "B".repeat(max_b64_bytes - prefix.len())),
        detail: ImageDetail::High,
    };
    assert!(exact_uri.validate().is_ok());

    let over_uri = ImageAttachment {
        data: format!("{prefix}{}", "B".repeat(max_b64_bytes - prefix.len() + 1)),
        detail: ImageDetail::High,
    };
    assert_validation_field(over_uri.validate(), "image");

    // Multi-byte UTF-8 junk is measured in bytes, not char count.
    let utf8_over = ImageAttachment {
        data: "中".repeat(max_b64_bytes / 3 + 1),
        detail: ImageDetail::Low,
    };
    assert!(utf8_over.data.len() > max_b64_bytes);
    assert_validation_field(utf8_over.validate(), "image");
}

#[test]
fn test_adv_image_span_meta_extreme_grid_dims_and_digest_avalanche() {
    let extreme = ImageSpanMeta {
        token_start: usize::MAX,
        num_tokens: 0,
        grid_t: u32::MAX,
        grid_h: 0,
        grid_w: u32::MAX,
        digest: [0xFF; 32],
    };
    let val = serde_json::to_value(extreme).expect("ser extreme");
    let back: ImageSpanMeta = serde_json::from_value(val).expect("de extreme");
    assert_eq!(back, extreme);

    // Every single bit flip in the 32-byte digest yields a distinct HashSet entry.
    let mut set = HashSet::with_capacity(257);
    let base = ImageSpanMeta {
        token_start: 0,
        num_tokens: 1,
        grid_t: 1,
        grid_h: 2,
        grid_w: 2,
        digest: [0_u8; 32],
    };
    assert!(set.insert(base));
    for bit in 0..256_usize {
        let mut d = [0_u8; 32];
        d[bit / 8] |= 1_u8 << (bit % 8);
        let flipped = ImageSpanMeta { digest: d, ..base };
        assert!(set.insert(flipped), "digest bit {bit} collided");
    }
    assert_eq!(set.len(), 257);
}

#[test]
fn test_adv_multimodal_chat_message_interleaving_empty_parts_and_tool_preservation() {
    let img_only = MultimodalChatMessage {
        role: "user".to_owned(),
        parts: vec![
            MultimodalPart::Image,
            MultimodalPart::Text {
                text: String::new(),
            },
            MultimodalPart::Image,
        ],
        reasoning_content: Some("r".to_owned()),
        tool_calls: vec![ChatToolCallMessage {
            id: Some("tc_1".to_owned()),
            function: ChatToolFunction {
                name: "inspect".to_owned(),
                arguments: json!({"idx": 0}),
            },
        }],
        tool_call_id: Some("call_parent".to_owned()),
    };
    assert!(img_only.has_images());
    let plain = img_only.to_plain_text_message();
    assert_eq!(plain.content, "");
    assert_eq!(plain.reasoning_content.as_deref(), Some("r"));
    assert_eq!(plain.tool_calls.len(), 1);
    assert_eq!(plain.tool_call_id.as_deref(), Some("call_parent"));

    // Roundtrip empty parts via serde.
    let empty_mm: MultimodalChatMessage =
        serde_json::from_value(json!({"role": "assistant"})).expect("de default parts");
    assert!(empty_mm.parts.is_empty());
    assert!(!empty_mm.has_images());

    // Malformed part tag rejected.
    assert!(serde_json::from_value::<MultimodalPart>(json!({"type": "video"})).is_err());
    assert!(serde_json::from_value::<MultimodalPart>(json!({"type": "text"})).is_err());
}

#[test]
fn test_adv_chat_message_deeply_nested_tool_arguments_and_missing_fields() {
    // 32-level nested JSON arguments roundtrip cleanly.
    let mut nested = json!({"leaf": "value 🚀"});
    for depth in 0..32 {
        nested = json!({ format!("d{depth}"): nested });
    }
    let msg = ChatMessage {
        role: "assistant".to_owned(),
        content: String::new(),
        reasoning_content: None,
        tool_calls: vec![ChatToolCallMessage {
            id: None,
            function: ChatToolFunction {
                name: "deep_call".to_owned(),
                arguments: nested.clone(),
            },
        }],
        tool_call_id: None,
    };
    let s = serde_json::to_string(&msg).expect("ser nested");
    let back: ChatMessage = serde_json::from_str(&s).expect("de nested");
    assert_eq!(back.tool_calls[0].function.arguments, nested);

    // Omitting `content` defaults to empty string; omitting `role` fails.
    let no_content: ChatMessage =
        serde_json::from_value(json!({"role": "tool", "tool_call_id": "c1"}))
            .expect("de without content");
    assert_eq!(no_content.content, "");
    assert!(serde_json::from_value::<ChatMessage>(json!({"content": "orphan"})).is_err());
}

#[test]
fn test_adv_response_constraint_adversarial_schemas_regex_and_lark_roundtrip() {
    let cases = [
        ResponseConstraint::JsonSchema {
            name: "unicode_schema_中文".to_owned(),
            schema: json!({
                "$defs": { "node": { "type": "object", "properties": { "next": { "$ref": "#/$defs/node" } } } },
                "anyOf": [{ "$ref": "#/$defs/node" }, { "type": "null" }]
            }),
        },
        ResponseConstraint::Regex {
            pattern: r#"^(?:\p{Han}+|"[\\"\n\t]+")$"#.to_owned(),
        },
        ResponseConstraint::Lark {
            grammar: "start: item (\",\" item)*\nitem: /[a-z0-9_]+/ | \"\\\"quoted\\\"\""
                .to_owned(),
        },
    ];
    for c in &cases {
        let j = serde_json::to_string(c).expect("ser");
        let back: ResponseConstraint = serde_json::from_str(&j).expect("de");
        assert_eq!(&back, c);
    }

    // Wrong tag casing or missing required fields must fail.
    for bad in [
        json!({"type": "json_object"}),
        json!({"type": "json_schema", "name": "x", "schema": {}}),
        json!({"type": "jsonSchema", "name": "missing_schema"}),
        json!({"type": "regex"}),
        json!({"type": "lark"}),
    ] {
        assert!(serde_json::from_value::<ResponseConstraint>(bad).is_err());
    }
}

#[test]
fn test_adv_finish_reason_mapping_completeness_and_serde_invalid_tags() {
    let all = [
        FinishReason::Stop,
        FinishReason::StopSequence,
        FinishReason::Length,
        FinishReason::ToolCalls,
        FinishReason::Cancelled,
    ];
    for r in all {
        for mapped in [r.as_openai_str(), r.as_anthropic_str()] {
            assert!(!mapped.is_empty());
            assert!(
                mapped.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'),
                "non snake_case mapping: {mapped}"
            );
        }
    }

    for bad in [
        "stopSequence",
        "toolCalls",
        "end_turn",
        "max_tokens",
        "STOP",
        "",
    ] {
        assert!(serde_json::from_value::<FinishReason>(json!(bad)).is_err());
    }
}

#[test]
fn test_adv_tool_call_and_tool_definition_malformed_json_and_non_object_arguments() {
    for args in [json!(null), json!(42), json!("raw"), json!([1, 2, 3])] {
        let tc = ToolCall {
            id: String::new(),
            name: "函数_fn".to_owned(),
            arguments: args.clone(),
        };
        let back: ToolCall =
            serde_json::from_value(serde_json::to_value(&tc).expect("ser")).expect("de");
        assert_eq!(back.arguments, args);
    }

    let custom_td: ToolDefinition = serde_json::from_value(json!({
        "type": "custom_tool",
        "function": { "name": "f" }
    }))
    .expect("custom type");
    assert_eq!(custom_td.kind, "custom_tool");
    assert!(serde_json::from_value::<ToolDefinition>(json!({"type": "function"})).is_err());
}

#[test]
fn test_adv_virtual_model_alias_extreme_defaults_and_serde_validation_gaps() {
    // Serde accepts arbitrary numeric values, so `ServerConfig::validate()` is the real gate.
    let hostile_alias: VirtualModelAlias = serde_json::from_value(json!({
        "reasoningEffort": "off",
        "defaultTemperature": -0.5,
        "defaultTopP": 0.0,
        "defaultMaxTokens": 0,
        "allowEffortOverride": false
    }))
    .expect("serde deserializes raw alias");

    let mut cfg = valid_server_config();
    cfg.aliases.insert("hostile".to_owned(), hostile_alias);
    assert_validation_field(cfg.validate(), "aliases.default_temperature");

    // Exact boundary alias values succeed.
    let mut edge_cfg = valid_server_config();
    edge_cfg.aliases.clear();
    edge_cfg.aliases.insert(
        "min_edge".to_owned(),
        serde_json::from_value(json!({
            "reasoningEffort": "xhigh",
            "defaultTemperature": 0.0,
            "defaultTopP": f32::MIN_POSITIVE,
            "defaultMaxTokens": 1
        }))
        .expect("min edge"),
    );
    edge_cfg.aliases.insert(
        "max_edge".to_owned(),
        serde_json::from_value(json!({
            "reasoningEffort": "high",
            "defaultTemperature": 2.0,
            "defaultTopP": 1.0,
            "defaultMaxTokens": MAX_GENERATION_TOKENS
        }))
        .expect("max edge"),
    );
    assert!(edge_cfg.validate().is_ok());
}

#[test]
fn test_adv_server_config_validate_alias_negative_temp_inf_top_p_and_multi_alias_scan() {
    let base_valid: VirtualModelAlias = serde_json::from_value(json!({
        "reasoningEffort": "low",
        "defaultTemperature": 0.5,
        "defaultTopP": 0.9,
        "defaultMaxTokens": 512
    }))
    .expect("valid alias");

    type AliasMutator = fn(&mut VirtualModelAlias);
    let cases: [(AliasMutator, &str); 7] = [
        (
            |a| a.default_temperature = -0.001,
            "aliases.default_temperature",
        ),
        (
            |a| a.default_temperature = f32::NEG_INFINITY,
            "aliases.default_temperature",
        ),
        (|a| a.default_top_p = -0.1, "aliases.default_top_p"),
        (|a| a.default_top_p = 1.001, "aliases.default_top_p"),
        (|a| a.default_top_p = f32::INFINITY, "aliases.default_top_p"),
        (|a| a.default_top_p = f32::NAN, "aliases.default_top_p"),
        (
            |a| a.default_max_tokens = MAX_GENERATION_TOKENS + 1,
            "aliases.default_max_tokens",
        ),
    ];

    for (mutate, expected_field) in cases {
        let mut cfg = valid_server_config();
        cfg.aliases.clear();
        for i in 0..31 {
            cfg.aliases
                .insert(format!("alias_{i:02}"), base_valid.clone());
        }
        let mut bad = base_valid.clone();
        mutate(&mut bad);
        cfg.aliases.insert("alias_31_poison".to_owned(), bad);
        assert_validation_field(cfg.validate(), expected_field);
    }
}

#[test]
fn test_adv_server_config_ipv4_mapped_ipv6_and_special_bind_addresses() {
    // IPv4 127.0.0.2 is in 127.0.0.0/8 loopback range -> allowed without api_key.
    let mut lo2 = valid_server_config();
    lo2.listen_addr = SocketAddr::from((Ipv4Addr::new(127, 0, 0, 2), 0));
    assert!(lo2.validate().is_ok());

    let mut lo_max_port = valid_server_config();
    lo_max_port.listen_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, u16::MAX));
    assert!(lo_max_port.validate().is_ok());

    // IPv4-mapped IPv6 `::ffff:127.0.0.1` is NOT `Ipv6Addr::is_loopback()` -> must fail closed!
    let v4_mapped_v6 = Ipv4Addr::LOCALHOST.to_ipv6_mapped();
    assert!(!v4_mapped_v6.is_loopback());

    let non_loopback_ips = [
        IpAddr::V6(v4_mapped_v6),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
        IpAddr::V4(Ipv4Addr::BROADCAST),
        IpAddr::V6(Ipv6Addr::new(0xFE80, 0, 0, 0, 0, 0, 0, 1)),
    ];
    for ip in non_loopback_ips {
        let mut cfg = valid_server_config();
        cfg.listen_addr = SocketAddr::new(ip, 8080);
        assert_validation_field(cfg.validate(), "api_key");
    }
}

#[test]
fn test_adv_server_config_api_key_timing_edge_cases_utf8_nul_and_length_extremes() {
    let long_key = "k".repeat(4096);
    let mut long_mismatch = long_key.clone();
    long_mismatch.pop();
    long_mismatch.push('x');

    for (secret, wrong_candidates) in [
        ("x", vec!["", "y", "xx", " x", "x "]),
        (
            "密钥🔑-token",
            vec!["密钥🔑-tokeN", " 密钥🔑-token", "密钥🔑-token\n", "密钥"],
        ),
        ("abc\0def", vec!["abc", "abc\0deg", "abc\0def\0"]),
        (long_key.as_str(), vec![long_mismatch.as_str(), "k"]),
    ] {
        let mut cfg = valid_server_config();
        cfg.api_key = Some(SecretString::from(secret.to_owned()));
        assert!(cfg.verify_api_key(Some(secret)), "exact key must pass");
        assert!(!cfg.verify_api_key(None));
        for wrong in wrong_candidates {
            assert!(
                !cfg.verify_api_key(Some(wrong)),
                "wrong key {wrong:?} matched {secret:?}"
            );
        }
    }
}

#[test]
fn test_adv_server_config_debug_redaction_never_leaks_secret_in_pretty_or_compact() {
    for secret in [
        "sk-short",
        "sk-with-\"quotes\"-and-\nnewline-[brackets]",
        &"S".repeat(512),
    ] {
        let mut cfg = valid_server_config();
        cfg.api_key = Some(SecretString::from(secret.to_owned()));
        let compact = format!("{cfg:?}");
        let pretty = format!("{cfg:#?}");
        assert!(compact.contains("[REDACTED]"));
        assert!(pretty.contains("[REDACTED]"));
        assert!(!compact.contains(secret));
        assert!(!pretty.contains(secret));
    }
}

#[test]
fn test_adv_server_config_resolve_alias_bracket_injection_and_edge_cases() {
    let cfg = valid_server_config();

    // Empty and pure-bracket names must never match.
    for nope in [
        "",
        "[]",
        "[1m]",
        "qwen4-instant[foo]bar",
        "qwen4-35b-a3b[1m",
    ] {
        assert!(
            cfg.resolve_alias(nope).is_none(),
            "unexpected alias match for {nope:?}"
        );
    }

    // Empty bracket suffix `[]` and double bracket `[1m][2m]` strip at first `[` when ending `]`.
    assert_eq!(
        cfg.resolve_alias("qwen4-35b-a3b[]")
            .map(|a| a.reasoning_effort),
        Some(ReasoningEffort::Low)
    );
    assert_eq!(
        cfg.resolve_alias("qwen4-instant[1m][2m]")
            .map(|a| a.reasoning_effort),
        Some(ReasoningEffort::Off)
    );

    // Bare `claude-` routes to default `qwen4-35b-a3b`.
    assert_eq!(
        cfg.resolve_alias("claude-").map(|a| a.reasoning_effort),
        Some(ReasoningEffort::Low)
    );

    // If `qwen4-instant` is removed, `claude-haiku` falls back to `qwen4-35b-a3b`.
    let mut no_instant = valid_server_config();
    no_instant.aliases.remove("qwen4-instant");
    assert_eq!(
        no_instant
            .resolve_alias("claude-haiku-4-5")
            .map(|a| a.reasoning_effort),
        Some(ReasoningEffort::Low)
    );

    // Empty aliases map returns `None` even for `claude-*`.
    let mut empty = valid_server_config();
    empty.aliases.clear();
    assert!(empty.resolve_alias("claude-opus-4").is_none());
    assert!(empty.resolve_alias("qwen4-35b-a3b").is_none());
}

#[test]
fn test_adv_server_config_yaml_profile_individual_override_guards_all_five_fields() {
    let dir = tempfile::tempdir().expect("tempdir");

    // `profile: fast` sets (Bits4, ZhEn, Bits4, Native, false).
    // Override each of the 5 fields individually in separate YAML files to prove every `has_*`
    // guard works independently.
    let cases = [
        (
            "dense.yaml",
            "modelDir: /m\nprofile: fast\ndenseBits: native\n",
            (
                DenseBits::Native,
                VocabFilter::ZhEn,
                LmHeadBits::Bits4,
                PleBits::Native,
                false,
            ),
        ),
        (
            "vocab.yaml",
            "modelDir: /m\nprofile: fast\nvocabFilter: all\n",
            (
                DenseBits::Bits4,
                VocabFilter::All,
                LmHeadBits::Bits4,
                PleBits::Native,
                false,
            ),
        ),
        (
            "lmhead.yaml",
            "modelDir: /m\nprofile: fast\nlmHeadBits: native\n",
            (
                DenseBits::Bits4,
                VocabFilter::ZhEn,
                LmHeadBits::Native,
                PleBits::Native,
                false,
            ),
        ),
        (
            "ple.yaml",
            "modelDir: /m\nprofile: fast\npleBits: bits3\n",
            (
                DenseBits::Bits4,
                VocabFilter::ZhEn,
                LmHeadBits::Bits4,
                PleBits::Bits3,
                false,
            ),
        ),
        (
            "pleres.yaml",
            "modelDir: /m\nprofile: fast\npleResident: true\n",
            (
                DenseBits::Bits4,
                VocabFilter::ZhEn,
                LmHeadBits::Bits4,
                PleBits::Native,
                true,
            ),
        ),
    ];

    for (fname, yaml, want) in cases {
        let path = dir.path().join(fname);
        std::fs::write(&path, yaml).expect("write yaml");
        let cfg = ServerConfig::load(Some(&path)).expect("load yaml");
        assert_eq!(cfg.profile, Some(RuntimeProfile::Fast));
        assert_eq!(
            (
                cfg.dense_bits,
                cfg.vocab_filter,
                cfg.lm_head_bits,
                cfg.ple_bits,
                cfg.ple_resident
            ),
            want,
            "failed override guard in {fname}"
        );
    }
}

#[test]
fn test_adv_server_config_yaml_legacy_bool_paged_kv_dflash2_and_secret_api_key() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("full.yaml");
    std::fs::write(
        &path,
        r#"
modelDir: "/models/qwen4"
qwen4PagedKv: true
pleDisk: true
allowMissingNax: true
dflash2Dir: "/models/dflash2"
dflash2Format: "mxfp4"
qwen4KvSpillDir: "/tmp/spill"
qwen4KvSnapshotDir: "/tmp/snaps"
maxPrefixCacheTokens: 131072
webDir: "/srv/web"
apiKey: "yaml-secret-xyz-999"
"#,
    )
    .expect("write full yaml");

    let cfg = ServerConfig::load(Some(&path)).expect("load full yaml");
    assert_eq!(cfg.qwen4_paged_kv, PagedKvPolicy::On);
    assert!(cfg.ple_disk);
    assert!(cfg.allow_missing_nax);
    assert_eq!(cfg.dflash2_dir, Some(PathBuf::from("/models/dflash2")));
    assert_eq!(cfg.dflash2_format.as_deref(), Some("mxfp4"));
    assert_eq!(cfg.qwen4_kv_spill_dir, Some(PathBuf::from("/tmp/spill")));
    assert_eq!(cfg.qwen4_kv_snapshot_dir, Some(PathBuf::from("/tmp/snaps")));
    assert_eq!(cfg.max_prefix_cache_tokens, Some(131_072));
    assert_eq!(cfg.web_dir, Some(PathBuf::from("/srv/web")));
    assert!(cfg.verify_api_key(Some("yaml-secret-xyz-999")));
    assert!(!format!("{cfg:?}").contains("yaml-secret-xyz-999"));
    assert!(cfg.validate().is_ok());

    let off_path = dir.path().join("off.yaml");
    std::fs::write(&off_path, "modelDir: /m\nqwen4PagedKv: false\n").expect("write off");
    let off_cfg = ServerConfig::load(Some(&off_path)).expect("load off");
    assert_eq!(off_cfg.qwen4_paged_kv, PagedKvPolicy::Off);
}

#[test]
fn test_adv_server_config_yaml_empty_file_comments_only_and_type_errors() {
    let dir = tempfile::tempdir().expect("tempdir");

    for (name, content) in [
        ("empty.yaml", ""),
        ("comments.yaml", "# only a comment\n   \n# another\n"),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, content).expect("write");
        let cfg = ServerConfig::load(Some(&p)).expect("empty/comment yaml loads defaults");
        assert_eq!(cfg.aliases.len(), 3);
        assert_validation_field(cfg.validate(), "model_dir");
    }

    for (idx, bad_yaml) in [
        "wiredLimitGib: huge\n",
        "listenAddr: not-a-socket-addr\n",
        "profile: ultra-fast\n",
        "mtpDraftDepth: -1\n",
        "denseBits: bits9\n",
        "qwen4PagedKv: 123\n",
    ]
    .into_iter()
    .enumerate()
    {
        let p = dir.path().join(format!("bad_{idx}.yaml"));
        std::fs::write(&p, bad_yaml).expect("write bad");
        assert!(
            matches!(ServerConfig::load(Some(&p)), Err(CoreError::Config(_))),
            "bad yaml #{idx} should fail with CoreError::Config"
        );
    }
}

#[test]
fn test_adv_server_config_yaml_custom_aliases_preserved_and_validated() {
    let dir = tempfile::tempdir().expect("tempdir");
    let p = dir.path().join("custom_aliases.yaml");
    std::fs::write(
        &p,
        r#"
modelDir: "/models/qwen4"
aliases:
  my-fast-bot:
    description: "Custom bot"
    reasoningEffort: "off"
    defaultTemperature: 0.1
    defaultTopP: 0.8
    defaultMaxTokens: 2048
    allowEffortOverride: false
"#,
    )
    .expect("write");
    let cfg = ServerConfig::load(Some(&p)).expect("load custom aliases");
    assert_eq!(cfg.aliases.len(), 1);
    assert!(cfg.aliases.contains_key("my-fast-bot"));
    assert!(!cfg.aliases.contains_key("qwen4-instant"));
    assert!(cfg.validate().is_ok());

    // Invalid custom alias inside YAML fails `validate()`.
    let bad = dir.path().join("bad_alias.yaml");
    std::fs::write(
        &bad,
        r#"
modelDir: "/models/qwen4"
aliases:
  broken:
    reasoningEffort: "high"
    defaultTemperature: 3.5
"#,
    )
    .expect("write bad alias");
    let bad_cfg = ServerConfig::load(Some(&bad)).expect("loads before validate");
    assert_validation_field(bad_cfg.validate(), "aliases.default_temperature");
}

#[test]
fn test_adv_server_config_path_resolution_relative_root_and_bare_filename() {
    let mut cfg = ServerConfig::default();
    cfg.model_dir = PathBuf::from(".");
    assert_eq!(
        cfg.resolved_tokenizer_path(),
        PathBuf::from("./tokenizer.json")
    );
    assert_eq!(
        cfg.resolved_chat_template_path(),
        PathBuf::from("./chat_template.jinja")
    );

    // Bare filename has `parent() == Some("")` -> relative `chat_template.jinja`.
    cfg.tokenizer_path = Some(PathBuf::from("tokenizer.json"));
    assert_eq!(
        cfg.resolved_chat_template_path(),
        PathBuf::from("chat_template.jinja")
    );

    // Root path `/` has `parent() == None` -> falls back to
    // `model_dir.join("chat_template.jinja")`.
    cfg.model_dir = PathBuf::from("/fallback_model");
    cfg.tokenizer_path = Some(PathBuf::from("/"));
    assert_eq!(
        cfg.resolved_chat_template_path(),
        PathBuf::from("/fallback_model/chat_template.jinja")
    );
}

#[test]
fn test_adv_server_config_apply_profile_pairwise_transitions_and_idempotence() {
    let mut cfg = valid_server_config();
    // Apply every ordered pair (p1 -> p2) and verify exact state + idempotence.
    for p1 in RuntimeProfile::ALL {
        for p2 in RuntimeProfile::ALL {
            cfg.apply_profile(p1);
            cfg.apply_profile(p2);
            let snapshot = (
                cfg.profile,
                cfg.dense_bits,
                cfg.vocab_filter,
                cfg.lm_head_bits,
                cfg.ple_bits,
                cfg.ple_resident,
            );
            assert_eq!(
                (
                    cfg.dense_bits,
                    cfg.vocab_filter,
                    cfg.lm_head_bits,
                    cfg.ple_bits,
                    cfg.ple_resident
                ),
                p2.resolved_settings()
            );
            cfg.apply_profile(p2);
            assert_eq!(
                (
                    cfg.profile,
                    cfg.dense_bits,
                    cfg.vocab_filter,
                    cfg.lm_head_bits,
                    cfg.ple_bits,
                    cfg.ple_resident
                ),
                snapshot
            );
        }
    }
}

#[test]
fn test_adv_server_config_load_none_without_file_returns_defaults() {
    let cfg = ServerConfig::load(None).expect("load(None) without file");
    assert_eq!(cfg.aliases.len(), default_aliases().len());
    assert!(cfg.mtp_draft_depth >= 1 && cfg.mtp_draft_depth <= 8);
    assert!(cfg.max_concurrency >= 1 && cfg.max_concurrency <= 128);
}

#[test]
fn test_adv_server_config_validate_priority_cascade_all_operational_fields() {
    let mut cfg = ServerConfig::default();
    cfg.model_dir = PathBuf::new();
    cfg.mtp_draft_depth = 0;
    cfg.max_concurrency = 0;
    cfg.max_body_bytes = 0;
    cfg.max_context_tokens = 0;
    cfg.max_prefix_cache_tokens = Some(0);
    cfg.rate_limit_rpm = Some(0);
    cfg.rate_limit_burst = Some(0);
    cfg.listen_addr = SocketAddr::from(([0, 0, 0, 0], 8080));
    cfg.api_key = Some(SecretString::from("  ".to_owned()));

    assert_validation_field(cfg.validate(), "model_dir");
    cfg.model_dir = PathBuf::from("/m");
    assert_validation_field(cfg.validate(), "mtp_draft_depth");
    cfg.mtp_draft_depth = 1;
    assert_validation_field(cfg.validate(), "max_concurrency");
    cfg.max_concurrency = 1;
    assert_validation_field(cfg.validate(), "max_body_bytes");
    cfg.max_body_bytes = 1;
    assert_validation_field(cfg.validate(), "max_context_tokens");
    cfg.max_context_tokens = 1;
    assert_validation_field(cfg.validate(), "max_prefix_cache_tokens");
    cfg.max_prefix_cache_tokens = Some(1);
    assert_validation_field(cfg.validate(), "rate_limit_rpm");
    cfg.rate_limit_rpm = Some(1);
    assert_validation_field(cfg.validate(), "rate_limit_burst");
    cfg.rate_limit_burst = Some(1);
    assert_validation_field(cfg.validate(), "api_key");
    cfg.api_key = None;
    assert_validation_field(cfg.validate(), "api_key");
    cfg.api_key = Some(SecretString::from("valid-key".to_owned()));
    assert!(cfg.validate().is_ok());
}

#[test]
fn test_adv_server_config_clone_independence_and_secret_preservation() {
    let mut orig = valid_server_config();
    orig.api_key = Some(SecretString::from("clone-secret-42".to_owned()));
    orig.cors_allowed_origins
        .push("https://a.example".to_owned());

    let mut cloned = orig.clone();
    orig.api_key = None;
    orig.aliases.clear();
    orig.cors_allowed_origins.clear();
    drop(orig);

    assert!(cloned.verify_api_key(Some("clone-secret-42")));
    assert!(!cloned.verify_api_key(Some("wrong")));
    assert_eq!(cloned.aliases.len(), 3);
    assert_eq!(cloned.cors_allowed_origins, vec!["https://a.example"]);

    cloned
        .cors_allowed_origins
        .push("https://b.example".to_owned());
    assert_eq!(cloned.cors_allowed_origins.len(), 2);
}

#[test]
fn test_adv_core_error_send_sync_display_and_edge_messages() {
    fn assert_send_sync_error<T: StdError + Send + Sync + 'static>() {}
    assert_send_sync_error::<CoreError>();

    let err = CoreError::Validation {
        field: "custom_field",
        reason: "line1\nline2 中文".to_owned(),
    };
    let s = err.to_string();
    assert!(s.contains("custom_field"));
    assert!(s.contains("line1\nline2 中文"));
    assert!(err.source().is_none());
}
