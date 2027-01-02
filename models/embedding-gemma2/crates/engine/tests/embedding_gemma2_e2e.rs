//! Strictly orthogonal, deterministic, zero-network E2E test suite for `embedding-gemma2`
//! (Domain D25 of `clade:VP-50`).
//!
//! Covers:
//! 1. Configuration parsing, defaults, `from_dir`, `SentenceTransformersConfig` merge, validation,
//!    5:1 sliding/full layer schedule, per-layer overrides, and default/proportional RoPE tables.
//! 2. Built-in task prompt registry (`builtin_prompts`) and `format_prompt` (case-insensitivity,
//!    document titles, Unicode/CJK, empty text, unknown task rejection).
//! 3. Matryoshka (MRL) truncation, BF16 mean pooling, L2 normalization, and cosine similarity
//!    mathematical invariants & edge cases.
//! 4. Multimodal image preprocessing (`decode_and_prepare_image`, `resized_size`, `soft_tokens`):
//!    PNG/JPEG/WebP/GIF, data URIs, RGBA alpha-on-white compositing, aspect ratios, pixel value
//!    range, and malformed/unsupported/oversized/header-bomb rejection.
//! 5. End-to-end synthetic tiny `EmbeddingGemma2Model` GPU execution on Metal (`metal_e2e`):
//!    text-only and multimodal (vision tower) checkpoint loading, `load_vision` toggle, missing /
//!    corrupt checkpoint rejection, determinism, single vs batch parity, MRL truncation, task
//!    prompting, pre-tokenized inputs, zero-PLE + custom `layer_scalar`, scratch growth > 256
//!    tokens, zero ghost state across calls, multi-image injection, and prefixed vs unprefixed
//!    weight layouts.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::disallowed_methods
)]

mod common;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use common::{
    assert_unit_norm, bf16_bytes,
    image::{craft_png_header, encode_solid_rgb_image, encode_solid_rgba_png},
    img_part, l2_norm, minimal_config_json, mm, parse_config_with_prompts, txt_part,
    write_config_dir,
};
use image::ImageFormat;
use serde_json::json;
use tensa_embedding_gemma2::{
    EmbedLoadOptions, EmbedOptions, EmbeddingGemma2Config, EmbeddingGemma2Error, MAX_SEQ_LEN,
    builtin_prompts, cosine_similarity, l2_normalize_inplace, mean_pool_truncate_normalize,
};
use tensa_gemma4_backbone::{
    Gemma4Error, LayerAttentionType, MAX_IMAGE_BYTES, decode_and_prepare_image, resized_size,
    soft_tokens,
};

// ===========================================================================
// Group A: Config Parsing, Validation, Layer Overrides, & RoPE Tables (11)
// ===========================================================================

#[test]
fn test_config_parse_minimal_defaults_populates_official_constants() {
    let cfg = parse_config_with_prompts(&minimal_config_json());
    cfg.text_config.validate().expect("minimal config is valid");

    assert_eq!(cfg.model_type, "embedding_gemma2");
    assert_eq!(cfg.boi_token_id, 255_999);
    assert_eq!(cfg.image_token_id, 258_880);
    assert_eq!(cfg.eoi_token_id, 258_882);
    assert_eq!(cfg.vision_soft_tokens_per_image, 280);
    assert!(cfg.vision_config.is_none());

    let tc = &cfg.text_config;
    assert_eq!(tc.model_type, "embedding_gemma2_text");
    assert_eq!(tc.embedding_dim, 768);
    assert_eq!(tc.head_dim, 256);
    assert_eq!(tc.sliding_window, 512);
    assert_eq!(tc.vocab_size, 262_144);
    assert_eq!(tc.max_position_embeddings, 262_144);
    assert!((tc.rms_norm_eps - 1e-6).abs() < 1e-12);
    assert_eq!(tc.pad_token_id, 0);
    assert_eq!(tc.bos_token_id, 2);
    assert_eq!(tc.eos_token_id, 1);
    assert_eq!(tc.hidden_size_per_layer_input, 0);
}

#[test]
fn test_config_parse_with_nested_vision_config() {
    let val = json!({
        "model_type": "embedding_gemma2",
        "boi_token_id": 255999,
        "image_token_id": 258880,
        "eoi_token_id": 258882,
        "vision_soft_tokens_per_image": 140,
        "text_config": {
            "hidden_size": 512,
            "embedding_dim": 768,
            "intermediate_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256
        },
        "vision_config": {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 16,
            "num_attention_heads": 12,
            "num_key_value_heads": 12,
            "head_dim": 64,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 10240,
            "use_clipped_linears": true,
            "standardize": false
        }
    });
    let cfg = parse_config_with_prompts(&val);
    assert_eq!(cfg.vision_soft_tokens_per_image, 140);
    let vc = cfg.vision_config.as_ref().expect("vision_config present");
    assert_eq!(vc.hidden_size, 768);
    assert_eq!(vc.intermediate_size, 3072);
    assert_eq!(vc.num_hidden_layers, 16);
    assert_eq!(vc.num_attention_heads, 12);
    assert_eq!(vc.num_key_value_heads, 12);
    assert_eq!(vc.head_dim, 64);
    assert_eq!(vc.patch_size, 16);
    assert_eq!(vc.pooling_kernel_size, 3);
    assert_eq!(vc.position_embedding_size, 10240);
    assert!(vc.use_clipped_linears);
    assert!(!vc.standardize);
}

#[test]
fn test_config_from_dir_loads_and_merges_sentence_transformers_prompts() {
    let st_json = json!({
        "prompts": {
            "query": "custom-query-prefix: ",
            "LegalCitation": "task: legal citation | query: "
        }
    });
    let dir = write_config_dir(
        &minimal_config_json().to_string(),
        Some(&st_json.to_string()),
    );

    let cfg = EmbeddingGemma2Config::from_dir(dir.path()).expect("from_dir");
    assert_eq!(
        cfg.format_prompt("hello", Some("query"), None)
            .expect("overridden query"),
        "custom-query-prefix: hello"
    );
    assert_eq!(
        cfg.format_prompt("case 42", Some("LegalCitation"), None)
            .expect("custom task"),
        "task: legal citation | query: case 42"
    );
    assert_eq!(
        cfg.format_prompt("x", Some("Clustering"), None)
            .expect("builtin preserved"),
        "task: clustering | query: x"
    );
}

#[test]
fn test_config_from_dir_rejects_wrong_model_type() {
    let mut bad = minimal_config_json();
    bad["model_type"] = json!("gemma4");
    bad["text_config"]["num_hidden_layers"] = json!(2);
    let dir = write_config_dir(&bad.to_string(), None);
    let err = EmbeddingGemma2Config::from_dir(dir.path()).expect_err("wrong model_type");
    assert!(
        matches!(err, EmbeddingGemma2Error::InvalidConfig(ref m) if m.contains("embedding_gemma2")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_config_from_dir_rejects_missing_and_malformed_json_and_ignores_bad_st_json() {
    let empty_dir = tempfile::tempdir().expect("tempdir");
    let err = EmbeddingGemma2Config::from_dir(empty_dir.path()).expect_err("missing config");
    assert!(matches!(err, EmbeddingGemma2Error::Io(_)));

    let bad_dir = write_config_dir("{not valid json", None);
    let err = EmbeddingGemma2Config::from_dir(bad_dir.path()).expect_err("malformed json");
    assert!(matches!(err, EmbeddingGemma2Error::Json(_)));

    let partial_dir = write_config_dir(&minimal_config_json().to_string(), Some("{corrupt"));
    let cfg = EmbeddingGemma2Config::from_dir(partial_dir.path())
        .expect("corrupt st json falls back to builtins");
    assert_eq!(
        cfg.format_prompt("test", Some("query"), None)
            .expect("builtin fallback"),
        "task: search result | query: test"
    );
}

#[test]
fn test_config_validate_rejects_zero_core_dimensions() {
    for field in [
        "hidden_size",
        "embedding_dim",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
    ] {
        let mut val = minimal_config_json();
        val["text_config"][field] = json!(0);
        let err = parse_config_with_prompts(&val)
            .text_config
            .validate()
            .expect_err(&format!("{field}=0 must fail validation"));
        assert!(
            matches!(err, EmbeddingGemma2Error::InvalidConfig(_)),
            "field={field} err={err:?}"
        );
    }
}

#[test]
fn test_config_validate_rejects_indivisible_kv_heads_and_bad_head_dim() {
    // Indivisible kv heads
    let mut val = minimal_config_json();
    val["text_config"]["num_attention_heads"] = json!(4);
    val["text_config"]["num_key_value_heads"] = json!(3);
    assert!(matches!(
        parse_config_with_prompts(&val).text_config.validate(),
        Err(EmbeddingGemma2Error::InvalidConfig(_))
    ));

    // head_dim == 0, not a multiple of 128, or > 512 must all be rejected.
    for bad_hd in [0_usize, 64, 192, 640] {
        let mut v = minimal_config_json();
        v["text_config"]["num_hidden_layers"] = json!(1);
        v["text_config"]["head_dim"] = json!(bad_hd);
        assert!(
            matches!(
                parse_config_with_prompts(&v).text_config.validate(),
                Err(EmbeddingGemma2Error::InvalidConfig(_))
            ),
            "head_dim={bad_hd} must fail"
        );
    }

    // Bad per-layer override head_dim (640 > 512) and kv_heads (3 does not divide 4)
    for ov in [
        json!({ "00": { "head_dim": 640 } }),
        json!({ "00": { "num_key_value_heads": 3 } }),
    ] {
        let mut v = minimal_config_json();
        v["text_config"]["per_layer_config"] = ov;
        assert!(
            parse_config_with_prompts(&v)
                .text_config
                .validate()
                .is_err()
        );
    }
}

#[test]
fn test_config_layer_type_default_5_to_1_schedule_and_explicit_override() {
    let mut val = minimal_config_json();
    val["text_config"]["num_hidden_layers"] = json!(12);
    let cfg = parse_config_with_prompts(&val);

    for l in 0..12 {
        let expected = if (l + 1) % 6 == 0 {
            LayerAttentionType::FullAttention
        } else {
            LayerAttentionType::SlidingAttention
        };
        assert_eq!(cfg.text_config.layer_type(l), expected, "layer {l}");
    }

    // Explicit prefix overrides layer 0 to full, trailing layers fall back to 5:1
    val["text_config"]["layer_types"] = json!(["full_attention", "sliding_attention"]);
    let cfg2 = parse_config_with_prompts(&val);
    assert_eq!(
        cfg2.text_config.layer_type(0),
        LayerAttentionType::FullAttention
    );
    assert_eq!(
        cfg2.text_config.layer_type(1),
        LayerAttentionType::SlidingAttention
    );
    assert_eq!(
        cfg2.text_config.layer_type(5),
        LayerAttentionType::FullAttention
    );
}

#[test]
fn test_config_per_layer_override_two_digit_and_single_digit_keys_and_max_helpers() {
    let mut val = minimal_config_json();
    val["text_config"]["head_dim"] = json!(128);
    val["text_config"]["per_layer_config"] = json!({
        "01": { "head_dim": 384, "num_key_value_heads": 4 },
        "1":  { "head_dim": 256, "num_key_value_heads": 1 },
        "3":  { "head_dim": 256, "num_key_value_heads": 1 }
    });
    let cfg = parse_config_with_prompts(&val);
    cfg.text_config.validate().expect("valid overrides");

    // Two-digit key "01" takes precedence over single-digit "1"
    assert_eq!(cfg.text_config.layer_head_dim(1), 384);
    assert_eq!(cfg.text_config.layer_kv_heads(1), 4);
    // Single-digit key "3" works when "03" is absent
    assert_eq!(cfg.text_config.layer_head_dim(3), 256);
    assert_eq!(cfg.text_config.layer_kv_heads(3), 1);
    // Layer 5 is FullAttention with no override -> defaults to head_dim * 2 = 256
    assert_eq!(cfg.text_config.layer_head_dim(5), 256);
    assert_eq!(cfg.text_config.layer_kv_heads(5), 2);

    assert_eq!(cfg.text_config.max_head_dim(), 384);
    assert_eq!(cfg.text_config.max_kv_heads(), 4);
}

#[test]
fn test_config_rope_tables_pos0_identity_unit_circle_and_theta_ordering() {
    let cfg = parse_config_with_prompts(&minimal_config_json());
    let (sl_cos, sl_sin) =
        cfg.text_config
            .build_rope_tables(LayerAttentionType::SlidingAttention, 256, 8);
    let (fl_cos, fl_sin) =
        cfg.text_config
            .build_rope_tables(LayerAttentionType::FullAttention, 256, 8);
    assert_eq!(sl_cos.len(), 8 * 128);
    assert_eq!(sl_sin.len(), 8 * 128);

    // Position 0 is exact identity
    for i in 0..128 {
        assert!((sl_cos[i] - 1.0).abs() < 1e-6);
        assert!(sl_sin[i].abs() < 1e-6);
        assert!((fl_cos[i] - 1.0).abs() < 1e-6);
        assert!(fl_sin[i].abs() < 1e-6);
    }

    // Unit circle invariant cos^2 + sin^2 == 1.0 everywhere
    for (&c, &s) in sl_cos.iter().zip(sl_sin.iter()) {
        assert!((c * c + s * s - 1.0).abs() < 1e-5);
    }

    // For index i > 0 at pos 1, sliding theta=10_000 gives strictly higher frequency than full
    // theta=1_000_000
    let idx = 128 + 32;
    assert!(
        sl_sin[idx].abs() > fl_sin[idx].abs(),
        "sliding sin {} should exceed full sin {}",
        sl_sin[idx],
        fl_sin[idx]
    );
}

#[test]
fn test_config_rope_proportional_boundary_factors_zero_one_and_clamped() {
    // partial_rotary_factor = 0.0 -> all identity
    let mut v0 = minimal_config_json();
    v0["text_config"]["rope_parameters"] = json!({
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "proportional", "partial_rotary_factor": 0.0},
        "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 1.0}
    });
    let cfg = parse_config_with_prompts(&v0);
    let (c0, s0) = cfg
        .text_config
        .build_rope_tables(LayerAttentionType::SlidingAttention, 128, 4);
    assert!(c0.iter().all(|&x| (x - 1.0).abs() < 1e-6));
    assert!(s0.iter().all(|&x| x.abs() < 1e-6));

    // partial_rotary_factor = 1.0 matches default mode bit-for-bit
    let (c1, s1) = cfg
        .text_config
        .build_rope_tables(LayerAttentionType::FullAttention, 128, 4);
    let def = parse_config_with_prompts(&minimal_config_json());
    let (cd, sd) = def
        .text_config
        .build_rope_tables(LayerAttentionType::FullAttention, 128, 4);
    assert_eq!(c1, cd);
    assert_eq!(s1, sd);

    // Out-of-bounds partial_rotary_factor (> 1.0 or < 0.0) clamps safely without panicking
    v0["text_config"]["rope_parameters"] = json!({
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "proportional", "partial_rotary_factor": -2.5},
        "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 5.0}
    });
    let clamped = parse_config_with_prompts(&v0);
    let (cn, sn) =
        clamped
            .text_config
            .build_rope_tables(LayerAttentionType::SlidingAttention, 128, 2);
    assert!(cn.iter().all(|&x| (x - 1.0).abs() < 1e-6));
    assert!(sn.iter().all(|&x| x.abs() < 1e-6));
    let (cp, sp) = clamped
        .text_config
        .build_rope_tables(LayerAttentionType::FullAttention, 128, 2);
    assert_eq!(cp.len(), 2 * 64);
    assert_eq!(sp.len(), 2 * 64);
}

// ===========================================================================
// Group B: Task Prompt Formatting & Builtin Prompt Registry (7)
// ===========================================================================

#[test]
fn test_prompts_builtin_catalog_covers_all_official_task_families() {
    let prompts = builtin_prompts();
    let expected = [
        ("query", "task: search result | query: "),
        ("document", "title: none | text: "),
        ("Retrieval-query", "task: search result | query: "),
        ("Retrieval-document", "title: none | text: "),
        ("Classification", "task: classification | query: "),
        ("MultilabelClassification", "task: classification | query: "),
        ("Clustering", "task: clustering | query: "),
        ("CodeRetrieval", "task: code retrieval | query: "),
        ("InstructionRetrieval", "task: code retrieval | query: "),
        ("FactChecking", "task: fact checking | query: "),
        ("QuestionAnswering", "task: question answering | query: "),
        ("STS", "task: sentence similarity | query: "),
        ("SentenceSimilarity", "task: sentence similarity | query: "),
        ("PairClassification", "task: sentence similarity | query: "),
        ("Summarization", "task: sentence similarity | query: "),
        ("Reranking", "task: search result | query: "),
        ("BitextMining", "task: search result | query: "),
    ];
    for (k, v) in expected {
        assert_eq!(
            prompts.get(k).map(String::as_str),
            Some(v),
            "mismatch for task {k}"
        );
    }
    assert_eq!(prompts.len(), 20);
}

#[test]
fn test_format_prompt_case_insensitive_lookup_and_whitespace_trimming() {
    let cfg = parse_config_with_prompts(&minimal_config_json());
    assert_eq!(
        cfg.format_prompt("rust", Some("  QUERY  "), None)
            .expect("QUERY"),
        "task: search result | query: rust"
    );
    assert_eq!(
        cfg.format_prompt("fn foo()", Some("coderetrieval"), None)
            .expect("coderetrieval"),
        "task: code retrieval | query: fn foo()"
    );
    assert_eq!(
        cfg.format_prompt("pair", Some("sts"), None).expect("sts"),
        "task: sentence similarity | query: pair"
    );
    // Whitespace-only task & title treated as absent
    assert_eq!(
        cfg.format_prompt("plain", Some("   "), Some("  \t "))
            .expect("whitespace ignored"),
        "plain"
    );
}

#[test]
fn test_format_prompt_document_with_title_vs_without_title() {
    let cfg = parse_config_with_prompts(&minimal_config_json());
    for (task, title, expected) in [
        (None, Some("  My Title  "), "title: My Title | text: body"),
        (
            Some("document"),
            Some("Report"),
            "title: Report | text: body",
        ),
        (
            Some("RETRIEVAL-DOCUMENT"),
            Some("Spec"),
            "title: Spec | text: body",
        ),
        (Some("document"), None, "title: none | text: body"),
    ] {
        assert_eq!(
            cfg.format_prompt("body", task, title).expect("format"),
            expected
        );
    }
}

#[test]
fn test_format_prompt_non_document_task_ignores_title_and_preserves_unicode_cjk() {
    let cfg = parse_config_with_prompts(&minimal_config_json());
    // Non-document task keeps task prefix rather than document title template
    assert_eq!(
        cfg.format_prompt("你好世界 🌍 | pipe\nline2", Some("query"), Some("Ignored"))
            .expect("unicode query"),
        "task: search result | query: 你好世界 🌍 | pipe\nline2"
    );
    assert_eq!(
        cfg.format_prompt("正文内容", Some("document"), Some("购物小票 🧾"))
            .expect("unicode doc"),
        "title: 购物小票 🧾 | text: 正文内容"
    );
}

#[test]
fn test_format_prompt_unknown_task_returns_invalid_input_listing_supported() {
    let cfg = parse_config_with_prompts(&minimal_config_json());
    let err = cfg
        .format_prompt("hello", Some("does_not_exist"), None)
        .expect_err("unknown task must fail");
    match err {
        EmbeddingGemma2Error::InvalidInput(msg) => {
            assert!(msg.contains("does_not_exist"), "msg={msg}");
            assert!(msg.contains("query"), "msg={msg}");
            assert!(msg.contains("Clustering"), "msg={msg}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn test_format_prompt_empty_text_with_and_without_task() {
    let cfg = parse_config_with_prompts(&minimal_config_json());
    assert_eq!(cfg.format_prompt("", None, None).expect("empty raw"), "");
    assert_eq!(
        cfg.format_prompt("", Some("query"), None)
            .expect("empty query"),
        "task: search result | query: "
    );
    assert_eq!(
        cfg.format_prompt("", Some("document"), Some("T"))
            .expect("empty doc with title"),
        "title: T | text: "
    );
}

#[test]
fn test_embed_options_load_options_and_input_enum_defaults_and_constants() {
    let opts = EmbedOptions::default();
    assert_eq!(opts.dimensions, None);
    assert!(opts.normalize);
    assert_eq!(opts.task, None);
    assert_eq!(opts.title, None);

    let load_opts = EmbedLoadOptions::default();
    assert!(load_opts.load_vision);
    assert_eq!(MAX_SEQ_LEN, 8192);

    let inp = mm(vec![txt_part("hi"), img_part("AAAA".to_owned())]);
    assert_eq!(inp.clone(), inp);
}

// ===========================================================================
// Group C: MRL Truncation, Mean Pooling, L2 Norm, & Cosine Math (8)
// ===========================================================================

#[test]
fn test_mean_pool_single_token_unnormalized_exact_bf16_values() {
    let vals = [1.5_f32, -2.25, 0.5, 4.0, -0.125, 3.0, 0.0, 7.5];
    let pooled = mean_pool_truncate_normalize(&bf16_bytes(&vals), 1, 8, 8, false);
    assert_eq!(pooled.len(), 8);
    for (got, expected) in pooled.iter().zip(vals.iter()) {
        assert!(
            (got - expected).abs() < 1e-3,
            "got={got} expected={expected}"
        );
    }
}

#[test]
fn test_mean_pool_multi_token_average_and_mrl_prefix_consistency() {
    let full_dim = 768;
    let seq_len = 5;
    let mut vals = Vec::with_capacity(seq_len * full_dim);
    for s in 0..seq_len {
        for d in 0..full_dim {
            vals.push(((s as f32 + 1.0) * 0.25) * (((d % 17) as f32) - 8.0) * 0.1);
        }
    }
    let bytes = bf16_bytes(&vals);
    let full_unnorm = mean_pool_truncate_normalize(&bytes, seq_len, full_dim, full_dim, false);

    for target_dim in [1_usize, 32, 64, 128, 256, 512, 768] {
        let trunc_unnorm =
            mean_pool_truncate_normalize(&bytes, seq_len, full_dim, target_dim, false);
        assert_eq!(trunc_unnorm.len(), target_dim);
        for i in 0..target_dim {
            assert!(
                (trunc_unnorm[i] - full_unnorm[i]).abs() < 1e-6,
                "dim={target_dim} idx={i}"
            );
        }

        let trunc_norm = mean_pool_truncate_normalize(&bytes, seq_len, full_dim, target_dim, true);
        assert_unit_norm(&trunc_norm, 1e-5);
    }
}

#[test]
fn test_mean_pool_zero_seq_len_zero_target_dim_and_oversized_target_dim() {
    let bytes = bf16_bytes(&[1.0, 2.0, 3.0, 4.0]);

    assert_eq!(
        mean_pool_truncate_normalize(&bytes, 0, 4, 4, true),
        vec![0.0_f32; 4]
    );
    assert!(mean_pool_truncate_normalize(&bytes, 1, 4, 0, true).is_empty());
    assert_eq!(
        mean_pool_truncate_normalize(&bytes, 1, 4, 99, false).len(),
        4
    );
}

#[test]
fn test_mean_pool_all_zero_input_with_normalize_safe_guard_no_nan() {
    let pooled = mean_pool_truncate_normalize(&bf16_bytes(&[0.0; 16]), 2, 8, 8, true);
    assert_eq!(pooled.len(), 8);
    assert!(pooled.iter().all(|&x| x == 0.0 && x.is_finite()));
}

#[test]
fn test_l2_normalize_inplace_unit_norm_idempotence_and_scaling_invariance() {
    let base = [3.0_f32, -4.0, 12.0, 0.0];
    let mut v1 = base;
    l2_normalize_inplace(&mut v1);
    assert!((l2_norm(&v1) - 1.0).abs() < 1e-6);

    // Idempotence
    let mut v2 = v1;
    l2_normalize_inplace(&mut v2);
    for (a, b) in v1.iter().zip(v2.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Positive scale invariance (1e-4 and 1e4)
    for scale in [1e-4_f32, 1e4] {
        let mut scaled: Vec<f32> = base.iter().map(|x| x * scale).collect();
        l2_normalize_inplace(&mut scaled);
        for (a, b) in scaled.iter().zip(v1.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    // Empty and below-epsilon guard (no NaN)
    let mut empty: [f32; 0] = [];
    l2_normalize_inplace(&mut empty);
    let mut tiny = [1e-20_f32, -1e-20];
    l2_normalize_inplace(&mut tiny);
    assert!(tiny.iter().all(|x| x.is_finite()));
}

#[test]
fn test_cosine_similarity_mathematical_properties() {
    let a = [1.0_f32, 2.0, 3.0, -1.0];
    let b = [2.0_f32, -1.0, 4.0, 0.5];
    let neg_a: Vec<f32> = a.iter().map(|x| -x).collect();
    let scaled_b: Vec<f32> = b.iter().map(|x| x * 7.5).collect();

    assert!((cosine_similarity(&a, &a) - 1.0).abs() < 1e-6);
    assert!((cosine_similarity(&a, &neg_a) + 1.0).abs() < 1e-6);
    assert!((cosine_similarity(&a, &b) - cosine_similarity(&b, &a)).abs() < 1e-6);
    assert!((cosine_similarity(&a, &b) - cosine_similarity(&a, &scaled_b)).abs() < 1e-6);

    assert!(cosine_similarity(&[1.0_f32, 0.0, -1.0, 0.0], &[0.0_f32, 1.0, 0.0, 1.0]).abs() < 1e-6);
}

#[test]
fn test_cosine_similarity_edge_cases_empty_mismatch_and_zero_vector() {
    assert_eq!(cosine_similarity(&[], &[]), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 2.0], &[1.0]), 0.0);
    assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 2.0], &[0.0, 0.0]), 0.0);
    assert!(cosine_similarity(&[1e-20, 0.0], &[1e-20, 0.0]).is_finite());
}

#[test]
fn test_cosine_similarity_equals_dot_product_for_unit_vectors_and_preserves_ranking() {
    let mut anchor = vec![1.0_f32, 0.8, 0.2, -0.1];
    let mut near = vec![0.95_f32, 0.75, 0.25, -0.05];
    let mut mid = vec![0.5_f32, 0.2, 0.8, 0.1];
    let mut far = vec![-0.9_f32, -0.7, -0.1, 0.5];
    for v in [&mut anchor, &mut near, &mut mid, &mut far] {
        l2_normalize_inplace(v);
    }
    let dot = |x: &[f32], y: &[f32]| -> f32 { x.iter().zip(y.iter()).map(|(a, b)| a * b).sum() };
    for cand in [&near, &mid, &far] {
        let cos = cosine_similarity(&anchor, cand);
        let dp = dot(&anchor, cand);
        assert!((cos - dp).abs() < 1e-6, "cos={cos} dp={dp}");
    }
    assert!(cosine_similarity(&anchor, &near) > cosine_similarity(&anchor, &mid));
    assert!(cosine_similarity(&anchor, &mid) > cosine_similarity(&anchor, &far));
}

// ===========================================================================
// Group D: Multimodal Image Preprocessing via `gemma4_backbone` (9)
// ===========================================================================

#[test]
fn test_image_preprocess_png_jpeg_webp_gif_formats_produce_valid_bf16_patches() {
    for fmt in [
        ImageFormat::Png,
        ImageFormat::Jpeg,
        ImageFormat::WebP,
        ImageFormat::Gif,
    ] {
        let b64 = encode_solid_rgb_image(48, 48, [180, 90, 45], fmt);
        let prep = decode_and_prepare_image(&b64, 16, 3, 280)
            .unwrap_or_else(|e| panic!("format {fmt:?} failed: {e}"));
        assert!(prep.patch_w >= 3 && prep.patch_w.is_multiple_of(3));
        assert!(prep.patch_h >= 3 && prep.patch_h.is_multiple_of(3));
        assert_eq!(
            prep.num_soft_tokens,
            (prep.patch_w / 3) * (prep.patch_h / 3)
        );
        assert_eq!(
            prep.patches_bf16.len(),
            prep.patch_w * prep.patch_h * 16 * 16 * 3
        );
        assert!(
            prep.patches_bf16
                .iter()
                .all(|v| v.to_f32().is_finite() && (-1.01..=1.01).contains(&v.to_f32())),
            "format {fmt:?} produced out-of-range pixel"
        );
    }
}

#[test]
fn test_image_preprocess_data_uri_prefix_variants_and_whitespace() {
    let raw_png = encode_solid_rgb_image(32, 32, [64, 128, 192], ImageFormat::Png);
    let base = decode_and_prepare_image(&raw_png, 16, 2, 16).expect("raw b64");

    for wrapped in [
        format!("data:image/png;base64,{raw_png}"),
        format!("  data:image/x-png;base64,{raw_png}\n"),
        format!("\t {raw_png}  "),
    ] {
        let prep = decode_and_prepare_image(&wrapped, 16, 2, 16).expect("data uri");
        assert_eq!(prep.patch_w, base.patch_w);
        assert_eq!(prep.patch_h, base.patch_h);
        assert_eq!(prep.patches_bf16, base.patches_bf16);
    }
}

#[test]
fn test_image_preprocess_rgba_alpha_compositing_onto_opaque_white() {
    // Fully transparent black (0, 0, 0, 0) composites onto white (255, 255, 255) -> +1.0
    let prep_t = decode_and_prepare_image(&encode_solid_rgba_png(32, 32, [0, 0, 0, 0]), 16, 2, 4)
        .expect("transparent");
    for &p in &prep_t.patches_bf16 {
        assert!(
            (p.to_f32() - 1.0).abs() < 0.02,
            "expected white +1.0, got {}",
            p.to_f32()
        );
    }

    // Opaque black (0, 0, 0, 255) -> -1.0
    let prep_o = decode_and_prepare_image(&encode_solid_rgba_png(32, 32, [0, 0, 0, 255]), 16, 2, 4)
        .expect("opaque");
    for &p in &prep_o.patches_bf16 {
        assert!(
            (p.to_f32() + 1.0).abs() < 0.02,
            "expected black -1.0, got {}",
            p.to_f32()
        );
    }

    // Half-alpha black (0, 0, 0, 128) composites onto white -> ~mid-gray (~0.0)
    let prep_h = decode_and_prepare_image(&encode_solid_rgba_png(32, 32, [0, 0, 0, 128]), 16, 2, 4)
        .expect("half alpha");
    let mean: f32 = prep_h.patches_bf16.iter().map(|v| v.to_f32()).sum::<f32>()
        / prep_h.patches_bf16.len() as f32;
    assert!(mean.abs() < 0.08, "expected mid-gray near 0.0, got {mean}");
}

#[test]
fn test_image_preprocess_resized_size_and_soft_tokens_aspect_ratios() {
    let (patch_size, pool, max_soft) = (16, 3, 280);
    let side = patch_size * pool;
    for (w, h) in [
        (1000, 1000),
        (1920, 1080),
        (1080, 1920),
        (4000, 100),
        (100, 4000),
        (8, 8),
        (1, 500),
        (500, 1),
    ] {
        let (tw, th) = resized_size(w, h, patch_size, pool, max_soft);
        assert!(
            tw >= side && tw.is_multiple_of(side),
            "({w},{h}) -> tw={tw}"
        );
        assert!(
            th >= side && th.is_multiple_of(side),
            "({w},{h}) -> th={th}"
        );
        let st = soft_tokens(w, h, patch_size, pool, max_soft);
        assert!(
            (1..=max_soft).contains(&st),
            "({w},{h}) -> soft_tokens={st} out of 1..={max_soft}"
        );
    }
}

#[test]
fn test_image_preprocess_different_pixel_colors_produce_distinct_patches() {
    let red = decode_and_prepare_image(
        &encode_solid_rgb_image(32, 32, [255, 0, 0], ImageFormat::Png),
        16,
        2,
        4,
    )
    .expect("red");
    let blue = decode_and_prepare_image(
        &encode_solid_rgb_image(32, 32, [0, 0, 255], ImageFormat::Png),
        16,
        2,
        4,
    )
    .expect("blue");
    assert_ne!(red.patches_bf16, blue.patches_bf16);
    // Pure red: R=+1, G=-1, B=-1
    assert!((red.patches_bf16[0].to_f32() - 1.0).abs() < 0.02);
    assert!((red.patches_bf16[1].to_f32() + 1.0).abs() < 0.02);
    assert!((red.patches_bf16[2].to_f32() + 1.0).abs() < 0.02);
}

#[test]
fn test_image_preprocess_rejects_invalid_base64_and_corrupt_bytes() {
    let payloads = [
        "!!!not-base64!!!".to_owned(),
        BASE64_STANDARD.encode(b"this is definitely not an image header"),
        BASE64_STANDARD.encode([0x89_u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
    ];
    for p in &payloads {
        assert!(matches!(
            decode_and_prepare_image(p, 16, 3, 280),
            Err(Gemma4Error::InvalidRequest(_))
        ));
    }
}

#[test]
fn test_image_preprocess_rejects_unsupported_bmp_format() {
    let bmp_b64 = encode_solid_rgb_image(16, 16, [120, 120, 120], ImageFormat::Bmp);
    let err = decode_and_prepare_image(&bmp_b64, 16, 2, 16).expect_err("BMP must be rejected");
    assert!(
        matches!(err, Gemma4Error::InvalidRequest(ref m) if m.contains("unsupported image format")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_image_preprocess_rejects_oversized_base64_payload() {
    let oversized = "A".repeat(MAX_IMAGE_BYTES.div_ceil(3) * 4 + 4);
    let err =
        decode_and_prepare_image(&oversized, 16, 3, 280).expect_err("oversized base64 rejected");
    assert!(
        matches!(err, Gemma4Error::InvalidRequest(ref m) if m.contains("exceeds")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_image_preprocess_rejects_extreme_dimensions_above_max_pixels() {
    // 5000x5000 exceeds MAX_IMAGE_PIXELS (4096*4096 = 16_777_216)
    let b64_px = BASE64_STANDARD.encode(craft_png_header(5000, 5000, true));
    let err_px =
        decode_and_prepare_image(&b64_px, 16, 3, 280).expect_err("5000x5000 bomb rejected");
    assert!(
        matches!(err_px, Gemma4Error::InvalidRequest(ref m) if m.contains("pixels")),
        "unexpected error: {err_px:?}"
    );

    // 20000x1 exceeds MAX_IMAGE_SIDE (16384)
    let b64_side = BASE64_STANDARD.encode(craft_png_header(20_000, 1, true));
    let err_side =
        decode_and_prepare_image(&b64_side, 16, 3, 280).expect_err("20000x1 side limit rejected");
    assert!(
        matches!(err_side, Gemma4Error::InvalidRequest(ref m) if m.contains("side") || m.contains("limit")),
        "unexpected error: {err_side:?}"
    );
}

// ===========================================================================
// Group E: End-to-End Synthetic Tiny `EmbeddingGemma2Model` GPU Tests (20)
// Isolated to macOS Metal so Linux/CUDA CI compiles with zero warnings.
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::Arc;

    use image::ImageFormat;
    use safetensors::tensor::TensorView;
    use tensa_embedding_gemma2::{
        EmbedInput, EmbedLoadOptions, EmbedOptions, EmbeddingGemma2Error, EmbeddingGemma2Model,
        MAX_SEQ_LEN, cosine_similarity,
    };

    use super::common::{
        assert_unit_finite,
        ckpt::{EMBED_DIM, SyntheticSpec, VOCAB_SIZE, write_synthetic_checkpoint},
        image::{encode_solid_rgb_image, encode_solid_rgba_png},
        img_part, max_abs_diff,
        metal::{assert_batch_matches_singles, load_synthetic_model, shared_metal},
        mm, mm_img, opts_dim, opts_task, txt, txt_part,
    };

    #[test]
    fn test_gpu_load_synthetic_text_only_checkpoint_and_inspect_metadata() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), true);
        assert_eq!(model.embedding_dim(), EMBED_DIM);
        assert!(!model.has_vision());
        assert!(model.memory_bytes() > 0);
        assert_eq!(model.config().text_config.num_hidden_layers, 2);
        let dbg = format!("{model:?}");
        assert!(dbg.contains("EmbeddingGemma2Model"));
        assert!(dbg.contains("embedding_dim"));
    }

    #[test]
    fn test_gpu_load_rejects_missing_tokenizer_corrupt_safetensors_and_missing_tensor() {
        let dev = shared_metal();

        // 1. Missing tokenizer.json
        let d1 = tempfile::tempdir().expect("tempdir");
        write_synthetic_checkpoint(d1.path(), SyntheticSpec::default());
        std::fs::remove_file(d1.path().join("tokenizer.json")).expect("rm tokenizer");
        let err =
            EmbeddingGemma2Model::load(Arc::clone(&dev), d1.path(), EmbedLoadOptions::default())
                .expect_err("missing tokenizer");
        assert!(matches!(err, EmbeddingGemma2Error::Tokenizer(_)), "{err:?}");

        // 2. Corrupt safetensors
        let d2 = tempfile::tempdir().expect("tempdir");
        write_synthetic_checkpoint(d2.path(), SyntheticSpec::default());
        std::fs::write(d2.path().join("model.safetensors"), b"corrupt-bytes").expect("corrupt");
        let err =
            EmbeddingGemma2Model::load(Arc::clone(&dev), d2.path(), EmbedLoadOptions::default())
                .expect_err("corrupt safetensors");
        assert!(
            matches!(
                err,
                EmbeddingGemma2Error::Safetensors(_)
                    | EmbeddingGemma2Error::Backend(_)
                    | EmbeddingGemma2Error::Io(_)
            ),
            "{err:?}"
        );

        // 3. Empty safetensors (missing required tensors)
        let d3 = tempfile::tempdir().expect("tempdir");
        write_synthetic_checkpoint(d3.path(), SyntheticSpec::default());
        let empty: Vec<(String, TensorView<'_>)> = Vec::new();
        let bytes = safetensors::serialize(empty, None).expect("empty st");
        std::fs::write(d3.path().join("model.safetensors"), bytes).expect("write empty st");
        let err = EmbeddingGemma2Model::load(dev, d3.path(), EmbedLoadOptions::default())
            .expect_err("missing tensor");
        assert!(matches!(err, EmbeddingGemma2Error::Backbone(_)), "{err:?}");
    }

    #[test]
    fn test_gpu_embed_single_text_unit_norm_and_finite() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let out = model
            .embed_batch(&[txt("hello world apple")], &EmbedOptions::default())
            .expect("embed");
        assert_eq!(out.dimensions, EMBED_DIM);
        assert_eq!(out.embeddings.len(), 1);
        assert_eq!(out.embeddings[0].len(), EMBED_DIM);
        assert_eq!(out.prompt_tokens, 5); // <bos> + 3 words + <eos>
        assert_unit_finite(&out.embeddings[0]);
    }

    #[test]
    fn test_gpu_embed_deterministic_across_repeated_calls() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let inp = [txt("costco receipt milk")];
        let a = model
            .embed_batch(&inp, &EmbedOptions::default())
            .expect("a");
        let b = model
            .embed_batch(&inp, &EmbedOptions::default())
            .expect("b");
        let diff = max_abs_diff(&a.embeddings[0], &b.embeddings[0]);
        assert!(diff < 1e-5, "non-deterministic diff={diff}");
        assert!((cosine_similarity(&a.embeddings[0], &b.embeddings[0]) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_gpu_embed_distinct_texts_produce_distinct_vectors_and_self_sim_dominates() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let out = model
            .embed_batch(
                &[
                    txt("rust metal gpu kernel"),
                    txt("rust metal gpu kernel"),
                    txt("apple milk costco receipt"),
                ],
                &EmbedOptions::default(),
            )
            .expect("embed");
        let sim_same = cosine_similarity(&out.embeddings[0], &out.embeddings[1]);
        let sim_diff = cosine_similarity(&out.embeddings[0], &out.embeddings[2]);
        assert!((sim_same - 1.0).abs() < 1e-5, "sim_same={sim_same}");
        assert!(
            sim_same > sim_diff + 1e-3,
            "expected self similarity > distinct: same={sim_same}, diff={sim_diff}"
        );
    }

    #[test]
    fn test_gpu_embed_single_vs_batch_parity_and_token_accounting() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let items = [
            txt("alpha beta"),
            txt("gamma delta matrix vector"),
            txt("one"),
        ];
        assert_batch_matches_singles(&model, &items, &EmbedOptions::default(), None, 1e-5, None)
            .expect("single vs batch parity");
    }

    #[test]
    fn test_gpu_embed_mrl_truncation_dimensions_and_unnormalized_prefix_exactness() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let inp = [txt("matrix vector gpu")];
        let full_raw = model
            .embed_batch(
                &inp,
                &EmbedOptions {
                    normalize: false,
                    ..EmbedOptions::default()
                },
            )
            .expect("full raw");

        for dim in [256_usize, 128, 64, 32, 1] {
            let trunc_raw = model
                .embed_batch(&inp, &opts_dim(dim, false))
                .expect("trunc raw");
            assert_eq!(trunc_raw.dimensions, dim);
            assert_eq!(trunc_raw.embeddings[0].len(), dim);
            let diff = max_abs_diff(&trunc_raw.embeddings[0], &full_raw.embeddings[0][..dim]);
            assert!(diff < 1e-5, "dim={dim} prefix diff={diff}");

            let trunc_norm = model
                .embed_batch(&inp, &opts_dim(dim, true))
                .expect("trunc norm");
            assert_unit_finite(&trunc_norm.embeddings[0]);
        }
    }

    #[test]
    fn test_gpu_embed_rejects_zero_and_oversized_dimensions_and_empty_batch() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        assert!(matches!(
            model.embed_batch(&[], &EmbedOptions::default()),
            Err(EmbeddingGemma2Error::InvalidInput(_))
        ));
        for bad_dim in [0, EMBED_DIM + 1] {
            assert!(matches!(
                model.embed_batch(&[txt("hello")], &opts_dim(bad_dim, true)),
                Err(EmbeddingGemma2Error::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn test_gpu_embed_task_prompt_and_title_affect_embedding_and_unknown_task_errors() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let inp = [txt("apple milk")];
        let plain = model
            .embed_batch(&inp, &EmbedOptions::default())
            .expect("plain");
        let query = model
            .embed_batch(&inp, &opts_task(Some("query"), None))
            .expect("query");
        let doc = model
            .embed_batch(&inp, &opts_task(Some("document"), Some("invoice")))
            .expect("doc");

        assert!(query.prompt_tokens > plain.prompt_tokens);
        assert!(doc.prompt_tokens > plain.prompt_tokens);
        assert!(cosine_similarity(&plain.embeddings[0], &query.embeddings[0]) < 0.9999);
        assert!(cosine_similarity(&query.embeddings[0], &doc.embeddings[0]) < 0.9999);

        let err = model
            .embed_batch(&inp, &opts_task(Some("nonexistent_task"), None))
            .expect_err("unknown task");
        assert!(matches!(err, EmbeddingGemma2Error::InvalidInput(_)));
    }

    #[test]
    fn test_gpu_embed_pretokenized_input_validation_and_execution() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let opts = EmbedOptions::default();
        let out = model
            .embed_batch(&[EmbedInput::Tokens(vec![2, 4, 5, 6, 1])], &opts)
            .expect("valid tokens");
        assert_eq!(out.prompt_tokens, 5);
        assert_unit_finite(&out.embeddings[0]);

        for bad in [vec![], vec![2, VOCAB_SIZE as u32], vec![2; MAX_SEQ_LEN + 1]] {
            assert!(matches!(
                model.embed_batch(&[EmbedInput::Tokens(bad)], &opts),
                Err(EmbeddingGemma2Error::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn test_gpu_embed_empty_text_and_unicode_cjk_fallback_no_panic() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let out = model
            .embed_batch(
                &[txt(""), txt("   "), txt("你好 世界 小票 牛奶")],
                &EmbedOptions::default(),
            )
            .expect("empty and cjk");
        assert_eq!(out.embeddings.len(), 3);
        for v in &out.embeddings {
            assert_unit_finite(v);
        }
    }

    #[test]
    fn test_gpu_embed_zero_ple_dim_and_custom_layer_scalar_checkpoint() {
        let spec = SyntheticSpec {
            ple_dim: 0,
            layer_scalar: Some(0.5),
            ..SyntheticSpec::default()
        };
        let (model, _dir) = load_synthetic_model(spec, false);
        let out = model
            .embed_batch(&[txt("rust kernel")], &EmbedOptions::default())
            .expect("zero ple + layer scalar");
        assert_unit_finite(&out.embeddings[0]);
    }

    #[test]
    fn test_gpu_embed_scratch_growth_long_sequence_above_initial_256_capacity() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let long_tokens: Vec<u32> = (0..300).map(|i| 4 + (i % 20) as u32).collect();
        let out = model
            .embed_batch(&[EmbedInput::Tokens(long_tokens)], &EmbedOptions::default())
            .expect("long sequence > 256");
        assert_eq!(out.prompt_tokens, 300);
        assert_unit_finite(&out.embeddings[0]);
    }

    #[test]
    fn test_gpu_embed_zero_ghost_state_short_long_short_sequence() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), false);
        let short = [txt("cat dog")];
        let long = [EmbedInput::Tokens(
            (0..290).map(|i| 4 + (i % 15) as u32).collect(),
        )];
        let opts = EmbedOptions::default();

        let first = model.embed_batch(&short, &opts).expect("first");
        let _ = model.embed_batch(&long, &opts).expect("long");
        let second = model.embed_batch(&short, &opts).expect("second");

        let diff = max_abs_diff(&first.embeddings[0], &second.embeddings[0]);
        assert!(diff < 1e-5, "ghost state leaked across calls: diff={diff}");
    }

    #[test]
    fn test_gpu_embed_text_only_model_rejects_image_with_vision_disabled() {
        let (model, _dir) = load_synthetic_model(SyntheticSpec::default(), true);
        let img_b64 = encode_solid_rgb_image(32, 32, [255, 0, 0], ImageFormat::Png);
        let err = model
            .embed_batch(&[mm_img(img_b64)], &EmbedOptions::default())
            .expect_err("text-only model must reject image");
        assert!(
            matches!(err, EmbeddingGemma2Error::VisionDisabled),
            "{err:?}"
        );
    }

    #[test]
    fn test_gpu_load_multimodal_checkpoint_with_vision_tower_and_load_vision_toggle() {
        let spec = SyntheticSpec {
            with_vision: true,
            ..SyntheticSpec::default()
        };
        let (with_v, _d1) = load_synthetic_model(spec, true);
        let (without_v, _d2) = load_synthetic_model(spec, false);

        assert!(with_v.has_vision());
        assert!(!without_v.has_vision());
        assert!(with_v.memory_bytes() > without_v.memory_bytes());

        let img = encode_solid_rgb_image(32, 32, [0, 255, 0], ImageFormat::Png);
        assert!(matches!(
            without_v.embed_batch(&[mm_img(img)], &EmbedOptions::default()),
            Err(EmbeddingGemma2Error::VisionDisabled)
        ));
    }

    #[test]
    fn test_gpu_embed_multimodal_image_only_and_text_plus_image_sensitivity() {
        let (model, _dir) = load_synthetic_model(
            SyntheticSpec {
                with_vision: true,
                ..SyntheticSpec::default()
            },
            true,
        );
        let red_png = encode_solid_rgb_image(32, 32, [255, 0, 0], ImageFormat::Png);
        let blue_png = encode_solid_rgb_image(32, 32, [0, 0, 255], ImageFormat::Png);
        let transp_png = encode_solid_rgba_png(32, 32, [0, 0, 0, 0]);

        let out = model
            .embed_batch(
                &[
                    mm_img(red_png.clone()),
                    mm_img(blue_png),
                    mm(vec![
                        txt_part("photo"),
                        img_part(format!("data:image/png;base64,{red_png}")),
                    ]),
                    mm(vec![
                        txt_part("photo"),
                        img_part(format!("data:image/png;base64,{transp_png}")),
                    ]),
                ],
                &EmbedOptions::default(),
            )
            .expect("multimodal batch");
        assert_eq!(out.embeddings.len(), 4);
        for v in &out.embeddings {
            assert_unit_finite(v);
        }
        let sim_rb = cosine_similarity(&out.embeddings[0], &out.embeddings[1]);
        assert!(sim_rb < 0.9999, "red vs blue image too similar: {sim_rb}");
        let sim_text_img = cosine_similarity(&out.embeddings[2], &out.embeddings[3]);
        assert!(
            sim_text_img < 0.9999,
            "red vs white-composited transparent image too similar: {sim_text_img}"
        );
    }

    #[test]
    fn test_gpu_embed_multimodal_empty_parts_and_corrupt_image_rejected_without_poisoning() {
        let (model, _dir) = load_synthetic_model(
            SyntheticSpec {
                with_vision: true,
                ..SyntheticSpec::default()
            },
            true,
        );
        let opts = EmbedOptions::default();

        assert!(matches!(
            model.embed_batch(&[mm(vec![])], &opts),
            Err(EmbeddingGemma2Error::InvalidInput(_))
        ));
        assert!(matches!(
            model.embed_batch(&[mm_img("not-valid-b64!!!".to_owned())], &opts),
            Err(EmbeddingGemma2Error::Backbone(_))
        ));

        let ok = model
            .embed_batch(&[txt("hello world")], &opts)
            .expect("recovery after error");
        assert_unit_finite(&ok.embeddings[0]);
    }

    #[test]
    fn test_gpu_embed_multimodal_multiple_images_in_single_item() {
        let (model, _dir) = load_synthetic_model(
            SyntheticSpec {
                with_vision: true,
                ..SyntheticSpec::default()
            },
            true,
        );
        let red = encode_solid_rgb_image(32, 32, [255, 0, 0], ImageFormat::Png);
        let blue = encode_solid_rgb_image(32, 32, [0, 0, 255], ImageFormat::Png);
        let opts = EmbedOptions::default();

        let one_img = model
            .embed_batch(&[mm(vec![txt_part("image"), img_part(red.clone())])], &opts)
            .expect("one image");
        let two_imgs = model
            .embed_batch(
                &[mm(vec![txt_part("image"), img_part(red), img_part(blue)])],
                &opts,
            )
            .expect("two images");

        assert!(two_imgs.prompt_tokens > one_img.prompt_tokens);
        assert_unit_finite(&two_imgs.embeddings[0]);
    }

    #[test]
    fn test_gpu_embed_unprefixed_language_model_weight_layout_matches_prefixed() {
        let (prefixed, _d1) = load_synthetic_model(SyntheticSpec::default(), false);
        let (unprefixed, _d2) = load_synthetic_model(
            SyntheticSpec {
                unprefixed_text: true,
                ..SyntheticSpec::default()
            },
            false,
        );
        let inp = [txt("rust metal gpu")];
        let a = prefixed
            .embed_batch(&inp, &EmbedOptions::default())
            .expect("prefixed");
        let b = unprefixed
            .embed_batch(&inp, &EmbedOptions::default())
            .expect("unprefixed");
        let diff = max_abs_diff(&a.embeddings[0], &b.embeddings[0]);
        assert!(diff < 1e-5, "prefixed vs unprefixed diff={diff}");
    }
}
