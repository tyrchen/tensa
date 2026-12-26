//! Standalone E2E test suite for `qwen4-rs-core` (`clade:VP-50` Domain D29).
//!
//! Covers every public primitive, enum, configuration loader, YAML profile precedence,
//! alias router, constant-time auth verifier, and validation boundary in `qwen4-rs-core`
//! with zero network calls and zero external model files.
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
    net::{Ipv4Addr, Ipv6Addr, SocketAddr},
    path::PathBuf,
    str::FromStr,
};

use secrecy::SecretString;
use serde_json::json;
use tensa_qwen4::core::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, CoreError, DEFAULT_PAGED_KV_THRESHOLD,
    DenseBits, FinishReason, ImageAttachment, ImageDetail, ImageSpanMeta, LmHeadBits,
    MAX_CHAT_MESSAGES, MAX_GENERATION_TOKENS, MAX_IMAGE_BYTES, MAX_IMAGES_PER_REQUEST,
    MAX_STATE_ID_BYTES, MAX_STOP_SEQUENCE_BYTES, MAX_STOP_SEQUENCES, MultimodalChatMessage,
    MultimodalPart, PagedKvPolicy, PleBits, ReasoningEffort, ResponseConstraint, RuntimeProfile,
    SamplingParams, ServerConfig, StateId, ToolCall, ToolDefinition, VERSION, VirtualModelAlias,
    VisionLoadPolicy, VocabFilter, default_aliases,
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
fn test_core_version_and_boundary_constants_consistency() {
    assert!(!VERSION.is_empty());
    assert!(
        VERSION.split('.').count() >= 3,
        "VERSION should be SemVer: {VERSION}"
    );
    assert_eq!(MAX_STATE_ID_BYTES, 64);
    assert_eq!(MAX_STOP_SEQUENCES, 8);
    assert_eq!(MAX_STOP_SEQUENCE_BYTES, 64);
    assert_eq!(MAX_GENERATION_TOKENS, 131_072);
    assert_eq!(MAX_CHAT_MESSAGES, 256);
    assert_eq!(MAX_IMAGES_PER_REQUEST, 16);
    assert_eq!(MAX_IMAGE_BYTES, 16 * 1024 * 1024);
    assert_eq!(DEFAULT_PAGED_KV_THRESHOLD, 32_768);
}

#[test]
fn test_core_state_id_generation_uniqueness_and_roundtrip() {
    let mut seen = HashSet::new();
    for _ in 0..64 {
        let id = StateId::generate();
        assert!(id.as_str().starts_with("st_"));
        assert_eq!(id.as_str().len(), 3 + 32);
        assert_eq!(id.to_string(), id.as_str());
        assert!(seen.insert(id.clone()), "duplicate generated StateId");

        let parsed = StateId::from_str(id.as_str()).expect("generated ID must parse");
        assert_eq!(parsed, id);
        let raw: String = id.clone().into();
        assert_eq!(StateId::try_from(raw).expect("try_from roundtrip"), id);

        let json_str = serde_json::to_string(&id).expect("serialize StateId");
        let back: StateId = serde_json::from_str(&json_str).expect("deserialize StateId");
        assert_eq!(back, id);
    }
}

#[test]
fn test_core_state_id_charset_length_and_path_traversal_rejection() {
    assert!(StateId::parse("a").is_ok());
    assert!(StateId::parse("A_0-z".repeat(12)).is_ok());
    assert!(StateId::parse("x".repeat(MAX_STATE_ID_BYTES)).is_ok());

    for bad in [
        "",
        &"x".repeat(MAX_STATE_ID_BYTES + 1),
        "../secret",
        "/etc/passwd",
        "dir\\file",
        "st_with space",
        "st_with.dot",
        "st_with:colon",
        "st_null\0byte",
        "st_中文",
    ] {
        assert_validation_field(StateId::parse(bad), "state_id");
        let serialized = serde_json::to_string(bad).expect("json string");
        assert!(
            serde_json::from_str::<StateId>(&serialized).is_err(),
            "serde must reject invalid StateId {bad:?}"
        );
    }
}

#[test]
fn test_core_reasoning_effort_aliases_template_strings_and_thinking_flags() {
    let cases = [
        (ReasoningEffort::Off, "off", false, &["off", "none"][..]),
        (ReasoningEffort::Low, "low", true, &["low", "minimal"][..]),
        (ReasoningEffort::High, "high", true, &["high", "medium"][..]),
        (ReasoningEffort::Xhigh, "xhigh", true, &["xhigh"][..]),
    ];

    for (variant, canonical, thinking, aliases) in cases {
        assert_eq!(variant.as_template_str(), canonical);
        assert_eq!(variant.thinking_enabled(), thinking);
        assert_eq!(
            serde_json::to_value(variant).expect("serialize"),
            json!(canonical)
        );
        for alias in aliases {
            let parsed: ReasoningEffort =
                serde_json::from_value(json!(alias)).expect("deserialize alias");
            assert_eq!(parsed, variant);
        }
    }

    for invalid in ["", "HIGH", "ultra", "auto"] {
        assert!(serde_json::from_value::<ReasoningEffort>(json!(invalid)).is_err());
    }
}

#[test]
fn test_core_dense_lm_head_ple_bits_parsing_display_and_target_bits() {
    // DenseBits
    assert_eq!(DenseBits::default(), DenseBits::Native);
    assert_eq!(DenseBits::Native.target_bits(), None);
    assert_eq!(DenseBits::Bits6.target_bits(), Some(6));
    assert_eq!(DenseBits::Bits4.target_bits(), Some(4));
    assert_eq!(DenseBits::Native.to_string(), "native");
    assert_eq!(DenseBits::Bits6.to_string(), "6");
    assert_eq!(DenseBits::Bits4.to_string(), "4");
    for (s, want) in [
        ("native", DenseBits::Native),
        (" 8 ", DenseBits::Native),
        ("DEFAULT", DenseBits::Native),
        ("6", DenseBits::Bits6),
        ("bits6", DenseBits::Bits6),
        ("Q6", DenseBits::Bits6),
        ("4", DenseBits::Bits4),
        ("Bits4", DenseBits::Bits4),
        ("q4", DenseBits::Bits4),
    ] {
        assert_eq!(s.parse::<DenseBits>().expect("parse DenseBits"), want);
    }
    assert_validation_field("5".parse::<DenseBits>(), "dense_bits");
    assert_eq!(
        serde_json::from_str::<DenseBits>("\"bits6\"").expect("serde"),
        DenseBits::Bits6
    );

    // LmHeadBits
    assert_eq!(LmHeadBits::default(), LmHeadBits::Native);
    assert_eq!(LmHeadBits::Native.target_bits(), None);
    assert_eq!(LmHeadBits::Bits4.target_bits(), Some(4));
    assert_eq!(LmHeadBits::Native.to_string(), "native");
    assert_eq!(LmHeadBits::Bits4.to_string(), "4");
    for (s, want) in [
        ("native", LmHeadBits::Native),
        ("6", LmHeadBits::Native),
        ("default", LmHeadBits::Native),
        ("4", LmHeadBits::Bits4),
        ("bits4", LmHeadBits::Bits4),
        ("Q4", LmHeadBits::Bits4),
    ] {
        assert_eq!(s.parse::<LmHeadBits>().expect("parse LmHeadBits"), want);
    }
    assert_validation_field("3".parse::<LmHeadBits>(), "lm_head_bits");
    assert_eq!(
        serde_json::to_value(LmHeadBits::Bits4).expect("ser"),
        json!("bits4")
    );

    // PleBits
    assert_eq!(PleBits::default(), PleBits::Native);
    assert_eq!(PleBits::Native.target_bits(), None);
    assert_eq!(PleBits::Bits3.target_bits(), Some(3));
    assert_eq!(PleBits::Native.to_string(), "native");
    assert_eq!(PleBits::Bits3.to_string(), "3");
    for (s, want) in [
        ("native", PleBits::Native),
        ("4", PleBits::Native),
        ("default", PleBits::Native),
        ("3", PleBits::Bits3),
        ("bits3", PleBits::Bits3),
        ("q3", PleBits::Bits3),
    ] {
        assert_eq!(s.parse::<PleBits>().expect("parse PleBits"), want);
    }
    assert_validation_field("2".parse::<PleBits>(), "ple_bits");
    assert_eq!(
        serde_json::to_value(PleBits::Bits3).expect("ser"),
        json!("bits3")
    );
}

#[test]
fn test_core_vocab_filter_and_vision_load_policy_roundtrip_and_rejection() {
    assert_eq!(VocabFilter::default(), VocabFilter::All);
    assert_eq!(VocabFilter::All.to_string(), "all");
    assert_eq!(VocabFilter::ZhEn.to_string(), "zh-en");
    for (s, want) in [
        ("all", VocabFilter::All),
        ("full", VocabFilter::All),
        ("none", VocabFilter::All),
        ("default", VocabFilter::All),
        ("zh-en", VocabFilter::ZhEn),
        ("ZHEN", VocabFilter::ZhEn),
        ("en-zh", VocabFilter::ZhEn),
        ("enzh", VocabFilter::ZhEn),
        ("cjk-en", VocabFilter::ZhEn),
    ] {
        assert_eq!(s.parse::<VocabFilter>().expect("parse VocabFilter"), want);
    }
    assert_validation_field("fr-de".parse::<VocabFilter>(), "vocab_filter");
    assert_eq!(
        serde_json::to_value(VocabFilter::ZhEn).expect("ser"),
        json!("zh-en")
    );
    assert_eq!(
        serde_json::from_value::<VocabFilter>(json!("zh-en")).expect("de"),
        VocabFilter::ZhEn
    );

    assert_eq!(VisionLoadPolicy::default(), VisionLoadPolicy::Lazy);
    assert_eq!(VisionLoadPolicy::Lazy.to_string(), "lazy");
    assert_eq!(VisionLoadPolicy::Eager.to_string(), "eager");
    assert_eq!(VisionLoadPolicy::Off.to_string(), "off");
    for (s, want) in [
        ("lazy", VisionLoadPolicy::Lazy),
        ("auto", VisionLoadPolicy::Lazy),
        ("on-demand", VisionLoadPolicy::Lazy),
        ("default", VisionLoadPolicy::Lazy),
        ("eager", VisionLoadPolicy::Eager),
        ("always", VisionLoadPolicy::Eager),
        ("on", VisionLoadPolicy::Eager),
        ("off", VisionLoadPolicy::Off),
        ("none", VisionLoadPolicy::Off),
        ("disabled", VisionLoadPolicy::Off),
    ] {
        assert_eq!(
            s.parse::<VisionLoadPolicy>()
                .expect("parse VisionLoadPolicy"),
            want
        );
    }
    assert_validation_field("deferred".parse::<VisionLoadPolicy>(), "vision_policy");
    assert_eq!(
        serde_json::to_value(VisionLoadPolicy::Eager).expect("ser"),
        json!("eager")
    );
}

#[test]
fn test_core_image_detail_pixel_budgets_and_override_clamping() {
    assert_eq!(ImageDetail::default(), ImageDetail::Auto);
    assert_eq!(ImageDetail::Low.pixel_budget(None), (65_536, 256 * 32 * 32));
    assert_eq!(
        ImageDetail::Auto.pixel_budget(None),
        (65_536, 1_280 * 32 * 32)
    );
    assert_eq!(
        ImageDetail::High.pixel_budget(None),
        (65_536, 2_560 * 32 * 32)
    );

    // Override >= MIN_PIXELS takes effect; override < MIN_PIXELS falls back to tier default.
    assert_eq!(
        ImageDetail::Low.pixel_budget(Some(65_536)),
        (65_536, 65_536)
    );
    assert_eq!(
        ImageDetail::Low.pixel_budget(Some(500_000)),
        (65_536, 500_000)
    );
    assert_eq!(
        ImageDetail::High.pixel_budget(Some(65_535)),
        (65_536, 2_560 * 32 * 32)
    );
    assert_eq!(
        ImageDetail::Auto.pixel_budget(Some(0)),
        (65_536, 1_280 * 32 * 32)
    );

    assert_eq!("".parse::<ImageDetail>().expect("empty"), ImageDetail::Auto);
    assert_eq!(
        " AUTO ".parse::<ImageDetail>().expect("auto"),
        ImageDetail::Auto
    );
    assert_eq!("low".parse::<ImageDetail>().expect("low"), ImageDetail::Low);
    assert_eq!(
        "HIGH".parse::<ImageDetail>().expect("high"),
        ImageDetail::High
    );
    assert_validation_field("ultra".parse::<ImageDetail>(), "detail");
    assert_eq!(ImageDetail::High.to_string(), "high");
}

#[test]
fn test_core_paged_kv_policy_string_bool_serde_and_from_str() {
    assert_eq!(PagedKvPolicy::default(), PagedKvPolicy::Auto);
    for (s, want) in [
        ("auto", PagedKvPolicy::Auto),
        ("on", PagedKvPolicy::On),
        ("true", PagedKvPolicy::On),
        ("1", PagedKvPolicy::On),
        ("yes", PagedKvPolicy::On),
        ("enabled", PagedKvPolicy::On),
        ("nvme", PagedKvPolicy::On),
        ("off", PagedKvPolicy::Off),
        ("false", PagedKvPolicy::Off),
        ("0", PagedKvPolicy::Off),
        ("no", PagedKvPolicy::Off),
        ("disabled", PagedKvPolicy::Off),
    ] {
        assert_eq!(s.parse::<PagedKvPolicy>().expect("parse policy"), want);
    }
    assert_validation_field("maybe".parse::<PagedKvPolicy>(), "qwen4_paged_kv");

    assert_eq!(
        serde_json::to_value(PagedKvPolicy::Auto).expect("ser"),
        json!("auto")
    );
    assert_eq!(
        serde_json::to_value(PagedKvPolicy::On).expect("ser"),
        json!("on")
    );
    assert_eq!(
        serde_json::to_value(PagedKvPolicy::Off).expect("ser"),
        json!("off")
    );
    assert_eq!(
        serde_json::from_value::<PagedKvPolicy>(json!(true)).expect("bool true"),
        PagedKvPolicy::On
    );
    assert_eq!(
        serde_json::from_value::<PagedKvPolicy>(json!(false)).expect("bool false"),
        PagedKvPolicy::Off
    );
    assert!(serde_json::from_value::<PagedKvPolicy>(json!(42)).is_err());
}

#[test]
fn test_core_runtime_profile_all_presets_descriptions_and_resolved_settings() {
    assert_eq!(RuntimeProfile::ALL.len(), 4);
    for profile in RuntimeProfile::ALL {
        assert!(!profile.description().is_empty());
        let s = profile.to_string();
        assert_eq!(s.parse::<RuntimeProfile>().expect("roundtrip"), profile);
        let j = serde_json::to_value(profile).expect("ser");
        assert_eq!(j, json!(s));
        assert_eq!(
            serde_json::from_value::<RuntimeProfile>(j).expect("de"),
            profile
        );
    }

    assert_eq!(
        RuntimeProfile::Native.resolved_settings(),
        (
            DenseBits::Native,
            VocabFilter::All,
            LmHeadBits::Native,
            PleBits::Native,
            true
        )
    );
    assert_eq!(
        RuntimeProfile::Balanced.resolved_settings(),
        (
            DenseBits::Bits6,
            VocabFilter::ZhEn,
            LmHeadBits::Native,
            PleBits::Native,
            false
        )
    );
    assert_eq!(
        RuntimeProfile::Fast.resolved_settings(),
        (
            DenseBits::Bits4,
            VocabFilter::ZhEn,
            LmHeadBits::Bits4,
            PleBits::Native,
            false
        )
    );
    assert_eq!(
        RuntimeProfile::Compact.resolved_settings(),
        (
            DenseBits::Bits4,
            VocabFilter::ZhEn,
            LmHeadBits::Bits4,
            PleBits::Bits3,
            false
        )
    );

    for (alias, expected) in [
        ("lossless", RuntimeProfile::Native),
        ("default", RuntimeProfile::Native),
        ("daily", RuntimeProfile::Balanced),
        ("quality", RuntimeProfile::Balanced),
        ("speed", RuntimeProfile::Fast),
        ("turbo", RuntimeProfile::Fast),
        ("low-mem", RuntimeProfile::Compact),
        ("lowmem", RuntimeProfile::Compact),
        ("36gb", RuntimeProfile::Compact),
    ] {
        assert_eq!(alias.parse::<RuntimeProfile>().expect("alias"), expected);
    }
    assert_validation_field("extreme".parse::<RuntimeProfile>(), "profile");
}

#[test]
fn test_core_sampling_params_defaults_greedy_and_penalty_predicates() {
    let p = SamplingParams::default();
    assert!(p.validate().is_ok());
    assert!(p.is_greedy());
    assert!(!p.has_penalties());
    assert_eq!(p.max_tokens, 2048);

    // JSON deserialization from `{}` matches `Default`.
    let from_empty: SamplingParams = serde_json::from_str("{}").expect("empty json");
    assert_eq!(from_empty, p);

    // `seed: None` is omitted from JSON; `Some` is serialized in camelCase.
    let raw = serde_json::to_value(&p).expect("serialize");
    assert!(raw.get("seed").is_none());
    assert_eq!(raw["maxTokens"], json!(2048));
    assert_eq!(raw["repetitionPenalty"], json!(1.0));

    let mut seeded = p.clone();
    seeded.seed = Some(12345);
    let raw_seeded = serde_json::to_value(&seeded).expect("ser seeded");
    assert_eq!(raw_seeded["seed"], json!(12345));

    // Penalties disable greedy shortcut even when temperature == 0.0.
    let mut rep = p.clone();
    rep.repetition_penalty = 1.05;
    assert!(rep.has_penalties());
    assert!(!rep.is_greedy());

    let mut pres = p.clone();
    pres.presence_penalty = -0.25;
    assert!(pres.has_penalties());
    assert!(!pres.is_greedy());

    let mut freq = p.clone();
    freq.frequency_penalty = 0.25;
    assert!(freq.has_penalties());
    assert!(!freq.is_greedy());

    let mut temp = p;
    temp.temperature = 0.01;
    assert!(!temp.has_penalties());
    assert!(!temp.is_greedy());
}

#[test]
fn test_core_sampling_params_float_range_nan_inf_rejection() {
    let check = |mutate: fn(&mut SamplingParams), field: &str| {
        let mut p = SamplingParams::default();
        mutate(&mut p);
        assert_validation_field(p.validate(), field);
    };

    check(|p| p.temperature = -0.001, "temperature");
    check(|p| p.temperature = 2.001, "temperature");
    check(|p| p.temperature = f32::NAN, "temperature");
    check(|p| p.temperature = f32::INFINITY, "temperature");

    check(|p| p.top_p = 0.0, "top_p");
    check(|p| p.top_p = -0.5, "top_p");
    check(|p| p.top_p = 1.001, "top_p");
    check(|p| p.top_p = f32::NAN, "top_p");

    check(|p| p.min_p = -0.01, "min_p");
    check(|p| p.min_p = 1.01, "min_p");
    check(|p| p.min_p = f32::NEG_INFINITY, "min_p");

    check(|p| p.repetition_penalty = 0.499, "repetition_penalty");
    check(|p| p.repetition_penalty = 2.001, "repetition_penalty");
    check(|p| p.repetition_penalty = f32::NAN, "repetition_penalty");

    check(|p| p.presence_penalty = -2.01, "presence_penalty");
    check(|p| p.presence_penalty = 2.01, "presence_penalty");
    check(|p| p.presence_penalty = f32::INFINITY, "presence_penalty");

    check(|p| p.frequency_penalty = -2.01, "frequency_penalty");
    check(|p| p.frequency_penalty = 2.01, "frequency_penalty");
    check(|p| p.frequency_penalty = f32::NAN, "frequency_penalty");

    // Exact inclusive boundaries must succeed.
    let mut edge = SamplingParams::default();
    edge.temperature = 2.0;
    edge.top_p = f32::MIN_POSITIVE;
    edge.min_p = 1.0;
    edge.repetition_penalty = 0.5;
    edge.presence_penalty = -2.0;
    edge.frequency_penalty = 2.0;
    assert!(edge.validate().is_ok());
}

#[test]
fn test_core_sampling_params_max_tokens_and_stop_sequences_limits() {
    let mut p = SamplingParams::default();
    p.max_tokens = 0;
    assert_validation_field(p.validate(), "max_tokens");

    p.max_tokens = MAX_GENERATION_TOKENS;
    assert!(p.validate().is_ok());
    p.max_tokens = MAX_GENERATION_TOKENS + 1;
    assert_validation_field(p.validate(), "max_tokens");

    p.max_tokens = 128;
    p.stop_sequences = (0..MAX_STOP_SEQUENCES)
        .map(|i| format!("STOP_{i}"))
        .collect();
    assert!(p.validate().is_ok());

    p.stop_sequences.push("EXTRA".to_owned());
    assert_validation_field(p.validate(), "stop");

    p.stop_sequences = vec![String::new()];
    assert_validation_field(p.validate(), "stop");

    p.stop_sequences = vec!["a".repeat(MAX_STOP_SEQUENCE_BYTES)];
    assert!(p.validate().is_ok());
    p.stop_sequences = vec!["a".repeat(MAX_STOP_SEQUENCE_BYTES + 1)];
    assert_validation_field(p.validate(), "stop");

    // Multi-byte UTF-8 byte-cap check: 22 * 3 = 66 bytes > 64 bytes even though char count is 22!
    p.stop_sequences = vec!["中".repeat(22)];
    assert_validation_field(p.validate(), "stop");
}

#[test]
fn test_core_response_constraint_all_variants_tagged_serde_roundtrip() {
    let variants = [
        ResponseConstraint::JsonObject,
        ResponseConstraint::JsonSchema {
            name: "result_v1".to_owned(),
            schema: json!({"type": "object", "properties": {"ok": {"type": "boolean"}}}),
        },
        ResponseConstraint::Regex {
            pattern: r"^[0-9]{4}-[0-9]{2}$".to_owned(),
        },
        ResponseConstraint::Lark {
            grammar: "start: /[a-z]+/".to_owned(),
        },
    ];

    for variant in &variants {
        let val = serde_json::to_value(variant).expect("serialize constraint");
        assert!(val.get("type").is_some(), "expected tagged `type` field");
        let back: ResponseConstraint = serde_json::from_value(val).expect("deserialize constraint");
        assert_eq!(&back, variant);
    }

    assert_eq!(
        serde_json::to_value(&ResponseConstraint::JsonObject).expect("ser"),
        json!({"type": "jsonObject"})
    );
    assert!(serde_json::from_value::<ResponseConstraint>(json!({"type": "unknown"})).is_err());
}

#[test]
fn test_core_finish_reason_openai_anthropic_mappings_and_serde() {
    let cases = [
        (FinishReason::Stop, "stop", "end_turn", "stop"),
        (
            FinishReason::StopSequence,
            "stop",
            "stop_sequence",
            "stop_sequence",
        ),
        (FinishReason::Length, "length", "max_tokens", "length"),
        (
            FinishReason::ToolCalls,
            "tool_calls",
            "tool_use",
            "tool_calls",
        ),
        (FinishReason::Cancelled, "stop", "end_turn", "cancelled"),
    ];

    for (reason, openai, anthropic, serde_tag) in cases {
        assert_eq!(reason.as_openai_str(), openai);
        assert_eq!(reason.as_anthropic_str(), anthropic);
        let j = serde_json::to_value(reason).expect("ser");
        assert_eq!(j, json!(serde_tag));
        assert_eq!(
            serde_json::from_value::<FinishReason>(j).expect("de"),
            reason
        );
    }
}

#[test]
fn test_core_tool_call_and_tool_definition_defaults_and_serde() {
    let tc = ToolCall {
        id: "call_abc123".to_owned(),
        name: "search_docs".to_owned(),
        arguments: json!({"query": "metal4", "limit": 5}),
    };
    let tc_val = serde_json::to_value(&tc).expect("ser ToolCall");
    let tc_back: ToolCall = serde_json::from_value(tc_val).expect("de ToolCall");
    assert_eq!(tc_back, tc);

    // Omitting `"type"` defaults to `"function"`.
    let td: ToolDefinition = serde_json::from_value(json!({
        "function": { "name": "ping", "parameters": { "type": "object" } }
    }))
    .expect("de ToolDefinition default type");
    assert_eq!(td.kind, "function");
    let td_val = serde_json::to_value(&td).expect("ser ToolDefinition");
    assert_eq!(td_val["type"], json!("function"));
}

#[test]
fn test_core_chat_message_optional_fields_skip_serializing() {
    let minimal = ChatMessage {
        role: "user".to_owned(),
        content: "hello".to_owned(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    };
    let val = serde_json::to_value(&minimal).expect("ser minimal");
    assert!(val.get("reasoning_content").is_none());
    assert!(val.get("tool_calls").is_none());
    assert!(val.get("tool_call_id").is_none());

    let assistant_with_tools = ChatMessage {
        role: "assistant".to_owned(),
        content: String::new(),
        reasoning_content: Some("need tool".to_owned()),
        tool_calls: vec![ChatToolCallMessage {
            id: Some("call_1".to_owned()),
            function: ChatToolFunction {
                name: "read".to_owned(),
                arguments: json!({"path": "Cargo.toml"}),
            },
        }],
        tool_call_id: None,
    };
    let back: ChatMessage =
        serde_json::from_value(serde_json::to_value(&assistant_with_tools).expect("ser"))
            .expect("de");
    assert_eq!(back, assistant_with_tools);
}

#[test]
fn test_core_image_attachment_validation_boundaries_and_defaults() {
    let att: ImageAttachment =
        serde_json::from_value(json!({ "data": "data:image/png;base64,iVBORw0KGgo=" }))
            .expect("de ImageAttachment");
    assert_eq!(att.detail, ImageDetail::Auto);
    assert!(att.validate().is_ok());

    for empty in ["", "   \n\t  "] {
        let bad = ImageAttachment {
            data: empty.to_owned(),
            detail: ImageDetail::Low,
        };
        assert_validation_field(bad.validate(), "image");
    }

    let max_b64_bytes = MAX_IMAGE_BYTES.div_ceil(3) * 4 + 128;
    let at_limit = ImageAttachment {
        data: "A".repeat(max_b64_bytes),
        detail: ImageDetail::High,
    };
    assert!(at_limit.validate().is_ok());

    let over_limit = ImageAttachment {
        data: "A".repeat(max_b64_bytes + 1),
        detail: ImageDetail::High,
    };
    assert_validation_field(over_limit.validate(), "image");
}

#[test]
fn test_core_multimodal_chat_message_conversion_and_plain_text_projection() {
    let empty_msg = ChatMessage {
        role: "assistant".to_owned(),
        content: String::new(),
        reasoning_content: Some("thinking".to_owned()),
        tool_calls: Vec::new(),
        tool_call_id: None,
    };
    let mm_empty: MultimodalChatMessage = empty_msg.clone().into();
    assert!(mm_empty.parts.is_empty());
    assert!(!mm_empty.has_images());
    assert_eq!(mm_empty.to_plain_text_message(), empty_msg);

    let mm = MultimodalChatMessage {
        role: "user".to_owned(),
        parts: vec![
            MultimodalPart::Text {
                text: "Compare ".to_owned(),
            },
            MultimodalPart::Image,
            MultimodalPart::Text {
                text: " and ".to_owned(),
            },
            MultimodalPart::Image,
            MultimodalPart::Text {
                text: ".".to_owned(),
            },
        ],
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    };
    assert!(mm.has_images());
    let plain = mm.to_plain_text_message();
    assert_eq!(plain.content, "Compare  and .");
    assert_eq!(plain.role, "user");

    let serialized = serde_json::to_value(&mm).expect("ser MultimodalChatMessage");
    assert_eq!(serialized["parts"][0]["type"], json!("text"));
    assert_eq!(serialized["parts"][1]["type"], json!("image"));
    let back: MultimodalChatMessage = serde_json::from_value(serialized).expect("de");
    assert_eq!(back, mm);
}

#[test]
fn test_core_image_span_meta_serde_hash_and_copy_semantics() {
    let span1 = ImageSpanMeta {
        token_start: 12,
        num_tokens: 64,
        grid_t: 1,
        grid_h: 16,
        grid_w: 16,
        digest: [0xAB_u8; 32],
    };
    let span_copy = span1;
    assert_eq!(span1, span_copy);

    let span2 = ImageSpanMeta {
        digest: [0xCD_u8; 32],
        ..span1
    };
    let mut set = HashSet::new();
    assert!(set.insert(span1));
    assert!(!set.insert(span_copy));
    assert!(set.insert(span2));

    let j = serde_json::to_value(span1).expect("ser ImageSpanMeta");
    assert_eq!(j["tokenStart"], json!(12));
    assert_eq!(j["numTokens"], json!(64));
    assert_eq!(j["gridH"], json!(16));
    let back: ImageSpanMeta = serde_json::from_value(j).expect("de ImageSpanMeta");
    assert_eq!(back, span1);
}

#[test]
fn test_core_virtual_model_alias_serde_defaults_and_full_roundtrip() {
    let minimal: VirtualModelAlias =
        serde_json::from_value(json!({ "reasoningEffort": "low" })).expect("de minimal alias");
    assert_eq!(minimal.description, "");
    assert_eq!(minimal.reasoning_effort, ReasoningEffort::Low);
    assert!((minimal.default_temperature - 0.0).abs() < f32::EPSILON);
    assert!((minimal.default_top_p - 1.0).abs() < f32::EPSILON);
    assert_eq!(minimal.default_max_tokens, 4096);
    assert!(minimal.allow_effort_override);

    let aliases = default_aliases();
    assert_eq!(aliases.len(), 3);
    assert_eq!(
        aliases["qwen4-instant"].reasoning_effort,
        ReasoningEffort::Off
    );
    assert!(!aliases["qwen4-instant"].allow_effort_override);
    assert_eq!(
        aliases["qwen4-reasoner"].reasoning_effort,
        ReasoningEffort::High
    );
    assert!(aliases["qwen4-reasoner"].allow_effort_override);
    assert_eq!(
        aliases["qwen4-35b-a3b"].reasoning_effort,
        ReasoningEffort::Low
    );
    assert!(aliases["qwen4-35b-a3b"].allow_effort_override);
}

#[test]
fn test_core_server_config_defaults_and_path_resolution() {
    let mut cfg = valid_server_config();
    assert_eq!(cfg.listen_addr, SocketAddr::from(([127, 0, 0, 1], 8080)));
    assert_eq!(cfg.wired_limit_gib, 48);
    assert!(cfg.mtp_enabled);
    assert_eq!(cfg.mtp_draft_depth, 3);
    assert!(cfg.ple_resident);
    assert!(!cfg.ple_disk);
    assert_eq!(cfg.max_body_bytes, 8 * 1024 * 1024);
    assert_eq!(cfg.max_concurrency, 64);
    assert_eq!(cfg.request_timeout_secs, 1800);
    assert_eq!(cfg.max_states, 32);
    assert_eq!(cfg.max_prefix_cache, 16);
    assert_eq!(cfg.max_context_tokens, 1_048_576);
    assert_eq!(cfg.qwen4_paged_kv, PagedKvPolicy::Auto);
    assert_eq!(cfg.qwen4_paged_kv_threshold, DEFAULT_PAGED_KV_THRESHOLD);
    assert_eq!(cfg.qwen4_kv_hot_tokens, 16_384);

    assert_eq!(
        cfg.resolved_tokenizer_path(),
        PathBuf::from("/models/qwen4-35b-a3b/tokenizer.json")
    );
    assert_eq!(
        cfg.resolved_chat_template_path(),
        PathBuf::from("/models/qwen4-35b-a3b/chat_template.jinja")
    );

    // Custom tokenizer_path shifts default chat_template_path to its sibling directory.
    cfg.tokenizer_path = Some(PathBuf::from("/custom/tok/tokenizer.json"));
    assert_eq!(
        cfg.resolved_tokenizer_path(),
        PathBuf::from("/custom/tok/tokenizer.json")
    );
    assert_eq!(
        cfg.resolved_chat_template_path(),
        PathBuf::from("/custom/tok/chat_template.jinja")
    );

    // Explicit chat_template_path wins over sibling derivation.
    cfg.chat_template_path = Some(PathBuf::from("/templates/custom.jinja"));
    assert_eq!(
        cfg.resolved_chat_template_path(),
        PathBuf::from("/templates/custom.jinja")
    );
}

#[test]
fn test_core_server_config_yaml_load_camel_case_and_empty_aliases_fallback() {
    let dir = tempfile::tempdir().expect("tempdir");
    let yaml_path = dir.path().join("server.yaml");
    std::fs::write(
        &yaml_path,
        r#"
listenAddr: "127.0.0.1:9090"
modelDir: "/weights/qwen4"
wiredLimitGib: 36
mtpEnabled: false
mtpDraftDepth: 2
maxConcurrency: 16
qwen4PagedKv: "on"
qwen4PagedKvThreshold: 65536
rateLimitRpm: 120
rateLimitBurst: 20
corsAllowedOrigins:
  - "https://studio.example.com"
aliases: {}
"#,
    )
    .expect("write yaml");

    let cfg = ServerConfig::load(Some(&yaml_path)).expect("load valid yaml");
    assert_eq!(cfg.listen_addr, SocketAddr::from(([127, 0, 0, 1], 9090)));
    assert_eq!(cfg.model_dir, PathBuf::from("/weights/qwen4"));
    assert_eq!(cfg.wired_limit_gib, 36);
    assert!(!cfg.mtp_enabled);
    assert_eq!(cfg.mtp_draft_depth, 2);
    assert_eq!(cfg.max_concurrency, 16);
    assert_eq!(cfg.qwen4_paged_kv, PagedKvPolicy::On);
    assert_eq!(cfg.qwen4_paged_kv_threshold, 65_536);
    assert_eq!(cfg.rate_limit_rpm, Some(120));
    assert_eq!(cfg.rate_limit_burst, Some(20));
    assert_eq!(cfg.cors_allowed_origins, vec!["https://studio.example.com"]);
    // Empty `aliases: {}` in YAML automatically falls back to `default_aliases()`.
    assert_eq!(cfg.aliases.len(), 3);
    assert!(cfg.validate().is_ok());

    // Malformed YAML returns `CoreError::Config`.
    let bad_path = dir.path().join("bad.yaml");
    std::fs::write(&bad_path, "listenAddr: [unclosed\n").expect("write bad yaml");
    assert!(matches!(
        ServerConfig::load(Some(&bad_path)),
        Err(CoreError::Config(_))
    ));

    // Missing YAML file returns `CoreError::Config`.
    assert!(matches!(
        ServerConfig::load(Some(&dir.path().join("missing.yaml"))),
        Err(CoreError::Config(_))
    ));
}

#[test]
fn test_core_server_config_yaml_profile_precedence_and_partial_overrides() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Profile alone populates all 5 settings.
    let compact_only = dir.path().join("compact.yaml");
    std::fs::write(
        &compact_only,
        "modelDir: /weights/qwen4\nprofile: compact\n",
    )
    .expect("write compact yaml");
    let c1 = ServerConfig::load(Some(&compact_only)).expect("load compact");
    assert_eq!(c1.profile, Some(RuntimeProfile::Compact));
    assert_eq!(c1.dense_bits, DenseBits::Bits4);
    assert_eq!(c1.vocab_filter, VocabFilter::ZhEn);
    assert_eq!(c1.lm_head_bits, LmHeadBits::Bits4);
    assert_eq!(c1.ple_bits, PleBits::Bits3);
    assert!(!c1.ple_resident);

    // 2. Explicit individual YAML keys override only their corresponding fields.
    let overridden = dir.path().join("override.yaml");
    std::fs::write(
        &overridden,
        r#"
modelDir: /weights/qwen4
profile: compact
vocabFilter: all
pleResident: true
denseBits: bits6
"#,
    )
    .expect("write override yaml");
    let c2 = ServerConfig::load(Some(&overridden)).expect("load override");
    assert_eq!(c2.profile, Some(RuntimeProfile::Compact));
    assert_eq!(c2.dense_bits, DenseBits::Bits6);
    assert_eq!(c2.vocab_filter, VocabFilter::All);
    assert_eq!(c2.lm_head_bits, LmHeadBits::Bits4);
    assert_eq!(c2.ple_bits, PleBits::Bits3);
    assert!(c2.ple_resident);
}

#[test]
fn test_core_server_config_apply_profile_transitions_all_four_presets() {
    let mut cfg = valid_server_config();
    for profile in [
        RuntimeProfile::Balanced,
        RuntimeProfile::Fast,
        RuntimeProfile::Compact,
        RuntimeProfile::Native,
    ] {
        cfg.apply_profile(profile);
        assert_eq!(cfg.profile, Some(profile));
        assert_eq!(
            (
                cfg.dense_bits,
                cfg.vocab_filter,
                cfg.lm_head_bits,
                cfg.ple_bits,
                cfg.ple_resident
            ),
            profile.resolved_settings()
        );
    }
}

#[test]
fn test_core_server_config_resolve_alias_exact_suffix_and_claude_tiers() {
    let cfg = valid_server_config();

    assert_eq!(
        cfg.resolve_alias("qwen4-reasoner")
            .map(|a| a.reasoning_effort),
        Some(ReasoningEffort::High)
    );
    // Bracketed context suffixes stripped only when terminated by `]`.
    assert_eq!(
        cfg.resolve_alias("qwen4-reasoner[1m]")
            .map(|a| a.reasoning_effort),
        Some(ReasoningEffort::High)
    );
    assert!(cfg.resolve_alias("qwen4-reasoner[1m").is_none());

    // Case-insensitive Claude tier mapping.
    assert_eq!(
        cfg.resolve_alias("CLAUDE-HAIKU-4-5[200k]")
            .map(|a| a.reasoning_effort),
        Some(ReasoningEffort::Off)
    );
    assert_eq!(
        cfg.resolve_alias("claude-sonnet-4-6")
            .map(|a| a.reasoning_effort),
        Some(ReasoningEffort::Low)
    );
    assert!(cfg.resolve_alias("gpt-4o").is_none());

    // Custom alias map without default names falls back to first entry for `claude-*`.
    let mut custom_aliases = HashMap::new();
    let custom_alias: VirtualModelAlias = serde_json::from_value(json!({
        "description": "custom",
        "reasoningEffort": "xhigh",
        "defaultTemperature": 0.3,
        "defaultTopP": 0.9,
        "defaultMaxTokens": 1024,
        "allowEffortOverride": true
    }))
    .expect("custom alias");
    custom_aliases.insert("only-custom".to_owned(), custom_alias);
    let mut custom_cfg = valid_server_config();
    custom_cfg.aliases = custom_aliases;
    assert_eq!(
        custom_cfg
            .resolve_alias("claude-opus-4")
            .map(|a| a.reasoning_effort),
        Some(ReasoningEffort::Xhigh)
    );
}

#[test]
fn test_core_server_config_api_key_redaction_and_constant_time_verify() {
    let open_cfg = valid_server_config();
    assert!(open_cfg.verify_api_key(None));
    assert!(open_cfg.verify_api_key(Some("anything")));
    let open_debug = format!("{open_cfg:?}");
    assert!(open_debug.contains("api_key: None"));

    let secret = "sk-qwen4-test-key-0123456789";
    let mut auth_cfg = valid_server_config();
    auth_cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let auth_debug = format!("{auth_cfg:?}");
    assert!(!auth_debug.contains(secret));
    assert!(auth_debug.contains("[REDACTED]"));

    assert!(auth_cfg.verify_api_key(Some(secret)));
    assert!(!auth_cfg.verify_api_key(None));
    assert!(!auth_cfg.verify_api_key(Some("")));
    assert!(!auth_cfg.verify_api_key(Some("sk-qwen4-test-key-012345678")));
    assert!(!auth_cfg.verify_api_key(Some("sk-qwen4-test-key-01234567890")));
    // Single-byte mismatch at start, middle, and end.
    assert!(!auth_cfg.verify_api_key(Some("Sk-qwen4-test-key-0123456789")));
    assert!(!auth_cfg.verify_api_key(Some("sk-qwen4-Test-key-0123456789")));
    assert!(!auth_cfg.verify_api_key(Some("sk-qwen4-test-key-0123456788")));
}

#[test]
fn test_core_server_config_validate_operational_numeric_bounds() {
    let check = |mutate: fn(&mut ServerConfig), field: &str| {
        let mut cfg = valid_server_config();
        mutate(&mut cfg);
        assert_validation_field(cfg.validate(), field);
    };

    check(|c| c.model_dir = PathBuf::new(), "model_dir");
    check(|c| c.mtp_draft_depth = 0, "mtp_draft_depth");
    check(|c| c.mtp_draft_depth = 9, "mtp_draft_depth");
    check(|c| c.max_concurrency = 0, "max_concurrency");
    check(|c| c.max_concurrency = 129, "max_concurrency");
    check(|c| c.max_body_bytes = 0, "max_body_bytes");
    check(
        |c| c.max_body_bytes = 64 * 1024 * 1024 + 1,
        "max_body_bytes",
    );
    check(|c| c.max_context_tokens = 0, "max_context_tokens");
    check(|c| c.max_context_tokens = 1_048_577, "max_context_tokens");
    check(
        |c| c.max_prefix_cache_tokens = Some(0),
        "max_prefix_cache_tokens",
    );
    check(|c| c.rate_limit_rpm = Some(0), "rate_limit_rpm");
    check(|c| c.rate_limit_burst = Some(0), "rate_limit_burst");

    // Exact legal upper/lower boundaries must pass.
    let mut edge = valid_server_config();
    edge.mtp_draft_depth = 8;
    edge.max_concurrency = 128;
    edge.max_body_bytes = 64 * 1024 * 1024;
    edge.max_context_tokens = 1_048_576;
    edge.max_prefix_cache_tokens = Some(1);
    edge.rate_limit_rpm = Some(1);
    edge.rate_limit_burst = Some(1);
    assert!(edge.validate().is_ok());
}

#[test]
fn test_core_server_config_validate_alias_bounds_rejection() {
    let mut cfg = valid_server_config();
    cfg.aliases
        .get_mut("qwen4-instant")
        .expect("instant")
        .default_temperature = 2.5;
    assert_validation_field(cfg.validate(), "aliases.default_temperature");

    let mut cfg2 = valid_server_config();
    cfg2.aliases
        .get_mut("qwen4-instant")
        .expect("instant")
        .default_temperature = f32::NAN;
    assert_validation_field(cfg2.validate(), "aliases.default_temperature");

    let mut cfg3 = valid_server_config();
    cfg3.aliases
        .get_mut("qwen4-reasoner")
        .expect("reasoner")
        .default_top_p = 0.0;
    assert_validation_field(cfg3.validate(), "aliases.default_top_p");

    let mut cfg4 = valid_server_config();
    cfg4.aliases
        .get_mut("qwen4-reasoner")
        .expect("reasoner")
        .default_max_tokens = 0;
    assert_validation_field(cfg4.validate(), "aliases.default_max_tokens");

    let mut cfg5 = valid_server_config();
    cfg5.aliases
        .get_mut("qwen4-35b-a3b")
        .expect("default")
        .default_max_tokens = MAX_GENERATION_TOKENS + 1;
    assert_validation_field(cfg5.validate(), "aliases.default_max_tokens");
}

#[test]
fn test_core_server_config_validate_ipv4_ipv6_loopback_and_remote_auth() {
    // IPv4 and IPv6 loopback succeed without api_key.
    let mut v4_lo = valid_server_config();
    v4_lo.listen_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, 8080));
    assert!(v4_lo.validate().is_ok());

    let mut v6_lo = valid_server_config();
    v6_lo.listen_addr = SocketAddr::from((Ipv6Addr::LOCALHOST, 8080));
    assert!(v6_lo.validate().is_ok());

    // Whitespace-only api_key is rejected even on loopback.
    let mut blank_key = v4_lo.clone();
    blank_key.api_key = Some(SecretString::from("   \t ".to_owned()));
    assert_validation_field(blank_key.validate(), "api_key");

    // Non-loopback IPv4 & IPv6 rejected without api_key unless explicitly overridden.
    for addr in [
        SocketAddr::from((Ipv4Addr::UNSPECIFIED, 8080)),
        SocketAddr::from((Ipv4Addr::new(192, 168, 1, 10), 8080)),
        SocketAddr::from((Ipv6Addr::UNSPECIFIED, 8080)),
    ] {
        let mut remote = valid_server_config();
        remote.listen_addr = addr;
        assert_validation_field(remote.validate(), "api_key");

        remote.allow_unauthenticated_remote = true;
        assert!(remote.validate().is_ok());

        remote.allow_unauthenticated_remote = false;
        remote.api_key = Some(SecretString::from("strong-token".to_owned()));
        assert!(remote.validate().is_ok());
    }
}

#[test]
fn test_core_error_display_and_std_error_source_chain() {
    let val_err = CoreError::Validation {
        field: "temperature",
        reason: "must be finite".to_owned(),
    };
    let rendered = val_err.to_string();
    assert!(rendered.contains("temperature"));
    assert!(rendered.contains("must be finite"));
    assert!(val_err.source().is_none());

    let dir = tempfile::tempdir().expect("tempdir");
    let cfg_err =
        ServerConfig::load(Some(&dir.path().join("nonexistent.yaml"))).expect_err("missing yaml");
    assert!(cfg_err.to_string().contains("configuration error"));
    assert!(cfg_err.source().is_some());
}
