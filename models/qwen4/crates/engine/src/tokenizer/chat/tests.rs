use super::{FALLBACK_QWEN4_TEMPLATE, strip_hf_generation_tags};
use crate::core::{ChatMessage, ReasoningEffort};

#[test]
fn test_should_strip_hf_generation_tags_and_render_effort() {
    let raw = "a{%- generation -%}b{%- endgeneration -%}c";
    assert_eq!(strip_hf_generation_tags(raw), "abc");

    let mut env = minijinja::Environment::new();
    env.add_template("chat", FALLBACK_QWEN4_TEMPLATE)
        .expect("template should compile");
    let msgs = vec![ChatMessage {
        role: "user".to_owned(),
        content: "Hello".to_owned(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    }];
    let off = env
        .get_template("chat")
        .expect("tmpl")
        .render(minijinja::context! {
            messages => minijinja::Value::from(minijinja::value::Serde(&msgs)),
            reasoning_effort => ReasoningEffort::Off.as_template_str(),
            add_generation_prompt => true,
        })
        .expect("render off");
    assert!(off.contains("Reasoning effort is set to off."));
    assert!(off.ends_with("<|im_start|>assistant\n<think></think>"));

    let high = env
        .get_template("chat")
        .expect("tmpl")
        .render(minijinja::context! {
            messages => minijinja::Value::from(minijinja::value::Serde(&msgs)),
            reasoning_effort => ReasoningEffort::High.as_template_str(),
            add_generation_prompt => true,
        })
        .expect("render high");
    assert!(high.contains("Reasoning effort is set to high."));
    assert!(high.ends_with("<|im_start|>assistant\n<think>"));
}

#[test]
fn test_should_detect_assistant_prefill_states() {
    use super::{assistant_prefill_has_content, is_assistant_prefill};

    let mk = |role: &str, content: &str| ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    };

    let user_only = vec![mk("user", "Build a page")];
    assert!(!is_assistant_prefill(&user_only));
    assert!(!assistant_prefill_has_content(&user_only));

    let mid_thinking = vec![
        mk("user", "Build a page"),
        ChatMessage {
            role: "assistant".to_owned(),
            content: String::new(),
            reasoning_content: Some("Let me plan the CSS...".to_owned()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
    ];
    assert!(is_assistant_prefill(&mid_thinking));
    assert!(!assistant_prefill_has_content(&mid_thinking));

    let mid_html = vec![
        mk("user", "Build a page"),
        mk("assistant", "<html><body><div>"),
    ];
    assert!(is_assistant_prefill(&mid_html));
    assert!(assistant_prefill_has_content(&mid_html));
}

#[test]
fn test_should_expand_image_placeholders_and_remap_checkpoints() {
    use super::{ImagePlaceholderSpec, expand_image_placeholders};

    const IMG_ID: u32 = 248_056;
    // [sys0, sys1, <|vision_start|>, <|image_pad|>, <|vision_end|>, q0, <|image_pad|>, q1,
    // gen0]
    let raw = vec![10, 11, 248_053, IMG_ID, 248_054, 20, IMG_ID, 21, 99];
    let raw_cps = vec![2, 8];
    let specs = vec![
        ImagePlaceholderSpec {
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [1_u8; 32],
        },
        ImagePlaceholderSpec {
            num_tokens: 2,
            grid_t: 1,
            grid_h: 2,
            grid_w: 4,
            digest: [2_u8; 32],
        },
    ];

    let out = expand_image_placeholders(&raw, &raw_cps, IMG_ID, &specs)
        .expect("expansion should succeed");
    assert_eq!(out.token_ids.len(), raw.len() + 3 + 1);
    assert_eq!(out.image_spans.len(), 2);
    assert_eq!(out.image_spans[0].token_start, 3);
    assert_eq!(out.image_spans[0].num_tokens, 4);
    assert_eq!(out.image_spans[1].token_start, 9);
    assert_eq!(out.image_spans[1].num_tokens, 2);
    assert_eq!(out.checkpoint_offsets, vec![2, 12]);
    assert!(out.token_ids[3..7].iter().all(|&id| id == IMG_ID));
    assert!(out.token_ids[9..11].iter().all(|&id| id == IMG_ID));

    // Mismatch must fail cleanly.
    assert!(expand_image_placeholders(&raw, &raw_cps, IMG_ID, &specs[..1]).is_err());
}

#[test]
fn test_should_strip_added_tokens_json_identically_to_serde_value() {
    use super::strip_added_tokens_json;

    // Complex JSON with escaped quotes, backslashes, brackets inside string literals, and a
    // nested `"added_tokens"` key inside `"model"` that MUST remain untouched.
    let sample = br#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 100, "content": "<|im_start|>", "special": true},
            {"id": 101, "content": "quote\"slash\\bracket[{}]end", "special": false}
        ],
        "model": {
            "type": "BPE",
            "added_tokens": ["nested-must-stay"],
            "vocab": {"a": 0, "b": 1}
        }
    }"#;

    let stripped = strip_added_tokens_json(sample).expect("must strip non-empty added_tokens");
    let actual: serde_json::Value =
        serde_json::from_slice(&stripped).expect("stripped output must be valid JSON");

    let mut expected: serde_json::Value = serde_json::from_slice(sample).expect("parse baseline");
    expected
        .get_mut("added_tokens")
        .and_then(serde_json::Value::as_array_mut)
        .expect("added_tokens array")
        .clear();
    assert_eq!(actual, expected);

    // Empty array (including whitespace) -> None.
    assert!(strip_added_tokens_json(b"{\"version\":\"1.0\",\"added_tokens\": [ \n\t ]}").is_none());
    // Missing or null -> None.
    assert!(strip_added_tokens_json(br#"{"version":"1.0","model":{}}"#).is_none());
    assert!(strip_added_tokens_json(br#"{"version":"1.0","added_tokens":null}"#).is_none());
    // Unicode-escaped key -> stripped.
    let escaped_key = br#"{"\u0061dded_tokens":[{"id":1,"content":"x"}],"version":"1.0"}"#;
    let escaped_out = strip_added_tokens_json(escaped_key).expect("unicode key stripped");
    let escaped_val: serde_json::Value = serde_json::from_slice(&escaped_out).expect("valid json");
    assert_eq!(escaped_val["added_tokens"], serde_json::json!([]));
}
