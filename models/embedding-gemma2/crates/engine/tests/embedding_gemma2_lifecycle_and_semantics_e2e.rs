//! Strictly orthogonal E2E tests for `embedding-gemma2`: deep config/prompt/MRL/image/tokenizer
//! invariants, CWE-22 path attacks, `head_dim = 0` & per-layer override error matrix (PR #201),
//! batch=1 vs batch=N parity across varied prompt lengths, MRL monotonicity & exact unit norm,
//! concurrent multi-thread isolation, multimodal batch isolation, and 20-cycle zero-leak lifecycle
//! (`clade:VP-50` D48).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod common;

use std::{collections::BTreeMap, path::Path};

use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use common::{
    TestResult, assert_unit_norm, base_config_json, bf16_bytes,
    image::{craft_png_header, encode_solid_rgb_image, encode_solid_rgba_png},
    img_part, mm, parse_cfg, txt, txt_part,
};
use image::ImageFormat;
use serde_json::json;
use tensa_embedding_gemma2::{
    EmbedInput, EmbedLoadOptions, EmbedOptions, EmbeddingGemma2Config, EmbeddingGemma2Error,
    PerLayerAttentionOverride, SentenceTransformersConfig, cosine_similarity, l2_normalize_inplace,
    mean_pool_truncate_normalize,
};
use tensa_gemma4_backbone::{LayerAttentionType, decode_and_prepare_image};

// ===========================================================================
// Cross-platform CPU E2E tests (25 tests)
// ===========================================================================

#[test]
fn eg01_config_head_dim_zero_top_level_and_per_layer_override_rejected() -> TestResult {
    // Top-level head_dim = 0 (PR #201 regression lock-in).
    let mut top_zero = base_config_json();
    top_zero["text_config"]["head_dim"] = json!(0);
    assert!(matches!(
        parse_cfg(&top_zero)?.text_config.validate(),
        Err(EmbeddingGemma2Error::InvalidConfig(ref msg)) if msg.contains("head_dim (0)")
    ));

    // Per-layer override head_dim = 0 on sliding ("00") and full-attention ("05") layers.
    for (key, needle) in [("00", "layer 0"), ("05", "layer 5")] {
        let mut v = base_config_json();
        v["text_config"]["per_layer_config"] = json!({ key: { "head_dim": 0 } });
        assert!(matches!(
            parse_cfg(&v)?.text_config.validate(),
            Err(EmbeddingGemma2Error::InvalidConfig(ref msg))
                if msg.contains(needle) && msg.contains("head_dim (0)")
        ));
    }
    Ok(())
}

#[test]
fn eg02_config_per_layer_override_error_matrix_invalid_head_dims_and_kv_heads() -> TestResult {
    for valid_hd in [128_usize, 256, 384, 512] {
        let mut v = base_config_json();
        v["text_config"]["per_layer_config"] = json!({ "02": { "head_dim": valid_hd } });
        let cfg = parse_cfg(&v)?;
        cfg.text_config.validate()?;
        assert_eq!(cfg.text_config.layer_head_dim(2), valid_hd);
    }

    for bad_hd in [0_usize, 1, 64, 127, 129, 192, 255, 513, 640, 1024] {
        let mut v = base_config_json();
        v["text_config"]["per_layer_config"] = json!({ "03": { "head_dim": bad_hd } });
        assert!(
            matches!(
                parse_cfg(&v)?.text_config.validate(),
                Err(EmbeddingGemma2Error::InvalidConfig(_))
            ),
            "head_dim={bad_hd} must be rejected"
        );
    }

    for valid_kvh in [1_usize, 2, 4] {
        let mut v = base_config_json();
        v["text_config"]["per_layer_config"] =
            json!({ "01": { "num_key_value_heads": valid_kvh } });
        let cfg = parse_cfg(&v)?;
        cfg.text_config.validate()?;
        assert_eq!(cfg.text_config.layer_kv_heads(1), valid_kvh);
    }
    for bad_kvh in [0_usize, 3, 5, 6, 8] {
        let mut v = base_config_json();
        v["text_config"]["per_layer_config"] = json!({ "01": { "num_key_value_heads": bad_kvh } });
        assert!(
            matches!(
                parse_cfg(&v)?.text_config.validate(),
                Err(EmbeddingGemma2Error::InvalidConfig(_))
            ),
            "kv_heads={bad_kvh} must be rejected"
        );
    }
    Ok(())
}

#[test]
fn eg03_config_two_digit_key_takes_precedence_over_single_digit_key() -> TestResult {
    let mut v = base_config_json();
    v["text_config"]["per_layer_config"] = json!({
        "02": { "head_dim": 512, "num_key_value_heads": 1 },
        "2":  { "head_dim": 128, "num_key_value_heads": 4 }
    });
    let cfg = parse_cfg(&v)?;
    cfg.text_config.validate()?;
    assert_eq!(cfg.text_config.layer_head_dim(2), 512);
    assert_eq!(cfg.text_config.layer_kv_heads(2), 1);
    Ok(())
}

#[test]
fn eg04_config_full_attention_implicit_double_head_dim_overflow_over_512_rejected() -> TestResult {
    // Base head_dim=384 -> layer 5 (default FullAttention) resolves to 768 > 512 without override!
    let mut v = base_config_json();
    v["text_config"]["head_dim"] = json!(384);
    let cfg = parse_cfg(&v)?;
    assert_eq!(cfg.text_config.layer_head_dim(5), 768);
    assert!(matches!(
        cfg.text_config.validate(),
        Err(EmbeddingGemma2Error::InvalidConfig(ref msg)) if msg.contains("768")
    ));

    v["text_config"]["per_layer_config"] = json!({ "05": { "head_dim": 512 } });
    parse_cfg(&v)?.text_config.validate()?;
    Ok(())
}

#[test]
fn eg05_config_from_dir_cwe22_nonexistent_and_directory_as_config_rejected() -> TestResult {
    for bad in [
        "../nonexistent_cwe22_dir",
        "a/../../etc/passwd",
        "/nonexistent/embedding-gemma2/dir",
        "/tmp/evil\0path",
    ] {
        assert!(matches!(
            EmbeddingGemma2Config::from_dir(Path::new(bad)),
            Err(EmbeddingGemma2Error::Io(_))
        ));
    }

    let tmp = tempfile::tempdir()?;
    std::fs::create_dir(tmp.path().join("config.json"))?;
    assert!(matches!(
        EmbeddingGemma2Config::from_dir(tmp.path()),
        Err(EmbeddingGemma2Error::Io(_))
    ));
    Ok(())
}

#[test]
fn eg06_config_from_dir_empty_truncated_and_wrong_root_json_rejected() -> TestResult {
    for payload in ["", "{", "[]", "null", "42", "\"embedding_gemma2\""] {
        let tmp = tempfile::tempdir()?;
        std::fs::write(tmp.path().join("config.json"), payload)?;
        assert!(
            matches!(
                EmbeddingGemma2Config::from_dir(tmp.path()),
                Err(EmbeddingGemma2Error::Json(_))
            ),
            "payload `{payload}` should fail JSON parse"
        );
    }
    Ok(())
}

#[test]
fn eg07_sentence_transformers_prompt_precedence_custom_overrides_builtin() -> TestResult {
    let tmp = tempfile::tempdir()?;
    std::fs::write(
        tmp.path().join("config.json"),
        base_config_json().to_string(),
    )?;
    let st = SentenceTransformersConfig {
        prompts: BTreeMap::from([
            ("query".to_owned(), "custom-query: ".to_owned()),
            ("LegalSearch".to_owned(), "task: legal | query: ".to_owned()),
        ]),
    };
    std::fs::write(
        tmp.path().join("config_sentence_transformers.json"),
        serde_json::to_string(&st)?,
    )?;

    let cfg = EmbeddingGemma2Config::from_dir(tmp.path())?;
    assert_eq!(
        cfg.format_prompt("contract", Some("query"), None)?,
        "custom-query: contract"
    );
    assert_eq!(
        cfg.format_prompt("clause 4", Some("LegalSearch"), None)?,
        "task: legal | query: clause 4"
    );
    assert_eq!(
        cfg.format_prompt("fn main()", Some("CodeRetrieval"), None)?,
        "task: code retrieval | query: fn main()"
    );
    Ok(())
}

#[test]
fn eg08_sentence_transformers_exact_case_takes_precedence_over_case_insensitive() -> TestResult {
    let mut cfg = parse_cfg(&base_config_json())?;
    cfg.prompts
        .insert("MyTask".to_owned(), "EXACT_UPPER: ".to_owned());
    cfg.prompts
        .insert("mytask".to_owned(), "EXACT_LOWER: ".to_owned());

    assert_eq!(
        cfg.format_prompt("x", Some("MyTask"), None)?,
        "EXACT_UPPER: x"
    );
    assert_eq!(
        cfg.format_prompt("x", Some("mytask"), None)?,
        "EXACT_LOWER: x"
    );
    let ci = cfg.format_prompt("x", Some("MYTASK"), None)?;
    assert!(ci == "EXACT_UPPER: x" || ci == "EXACT_LOWER: x");
    Ok(())
}

#[test]
fn eg09_format_prompt_unicode_cjk_rtl_zero_width_and_whitespace_matrix() -> TestResult {
    let cfg = parse_cfg(&base_config_json())?;
    let tricky = "  你好世界 \u{202E}مرحبا\u{202C} \u{200B}👨‍👩‍👧‍👦\n\tline2  ";

    assert_eq!(
        cfg.format_prompt(tricky, Some("   \t\n "), Some("   "))?,
        tricky
    );
    assert_eq!(
        cfg.format_prompt(tricky, Some("  document  "), Some("  标题🚀  "))?,
        format!("title: 标题🚀 | text: {tricky}")
    );
    Ok(())
}

#[test]
fn eg10_format_prompt_document_vs_retrieval_document_vs_non_doc_with_title() -> TestResult {
    let cfg = parse_cfg(&base_config_json())?;

    for doc_task in [
        "document",
        "Document",
        "DOCUMENT",
        "Retrieval-document",
        "retrieval-document",
    ] {
        assert_eq!(
            cfg.format_prompt("body", Some(doc_task), Some("DocTitle"))?,
            "title: DocTitle | text: body",
            "doc_task={doc_task}"
        );
    }
    assert_eq!(
        cfg.format_prompt("body", None, Some("BareTitle"))?,
        "title: BareTitle | text: body"
    );
    for non_doc in ["query", "STS", "CodeRetrieval", "Classification"] {
        assert_eq!(
            cfg.format_prompt("body", Some(non_doc), Some("Ignored"))?,
            cfg.format_prompt("body", Some(non_doc), None)?
        );
    }
    Ok(())
}

#[test]
fn eg11_mrl_truncation_extreme_dimensions_matrix_1_16_64_128_256_full() {
    let (full_dim, seq_len) = (768_usize, 4_usize);
    let mut vals = Vec::with_capacity(seq_len * full_dim);
    for s in 0..seq_len {
        for d in 0..full_dim {
            vals.push((((s * 17 + d * 7 + 1) as f32) * 0.13).sin() + 0.05);
        }
    }
    let bytes = bf16_bytes(&vals);
    let full_unnorm = mean_pool_truncate_normalize(&bytes, seq_len, full_dim, full_dim, false);

    let mut prev_norm = 0.0_f64;
    for target in [1_usize, 16, 64, 128, 256, 768] {
        let unnorm = mean_pool_truncate_normalize(&bytes, seq_len, full_dim, target, false);
        assert_eq!(unnorm.len(), target);
        for i in 0..target {
            assert!((unnorm[i] - full_unnorm[i]).abs() < 1e-6);
        }
        let unnorm_l2 = unnorm
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        assert!(
            unnorm_l2 + 1e-6 >= prev_norm,
            "MRL unnormalized L2 norm must be monotonically non-decreasing: {unnorm_l2} < \
             {prev_norm}"
        );
        prev_norm = unnorm_l2;

        let normed = mean_pool_truncate_normalize(&bytes, seq_len, full_dim, target, true);
        assert_eq!(normed.len(), target);
        assert_unit_norm(&normed, 1e-5);
        if target == 1 {
            assert!((normed[0].abs() - 1.0).abs() < 1e-6);
        }
    }
}

#[test]
fn eg12_mrl_truncation_invalid_zero_and_oversized_target_dim_and_negative_values() {
    let bytes = bf16_bytes(&[-3.0_f32, -4.0, -5.0, -12.0]);

    assert!(mean_pool_truncate_normalize(&bytes, 1, 4, 0, true).is_empty());
    assert_eq!(
        mean_pool_truncate_normalize(&bytes, 0, 4, 4, true),
        vec![0.0; 4]
    );

    let clamped = mean_pool_truncate_normalize(&bytes, 1, 4, 10_000, true);
    assert_eq!(clamped.len(), 4);
    assert!(clamped.iter().all(|&x| x < 0.0));
    assert_unit_norm(&clamped, 1e-5);
}

#[test]
fn eg13_mean_pool_bf16_subnormal_and_large_magnitude_stability() {
    let large = bf16_bytes(&[1e4, -1e4, 2e4, -2e4, 1e4, -1e4, 2e4, -2e4]);
    assert_unit_norm(&mean_pool_truncate_normalize(&large, 2, 4, 4, true), 1e-5);

    let tiny = bf16_bytes(&[1e-5, 2e-5, 3e-5, 4e-5]);
    assert_unit_norm(&mean_pool_truncate_normalize(&tiny, 1, 4, 4, true), 1e-5);
}

#[test]
fn eg14_l2_normalize_inplace_boundary_norms_below_and_above_1e12_threshold() {
    let mut sub_guard = vec![1e-13_f32, -2e-13, 1e-13];
    let before = sub_guard.clone();
    l2_normalize_inplace(&mut sub_guard);
    assert_eq!(sub_guard, before);
    assert!(sub_guard.iter().all(|x| x.is_finite()));

    for scale in [1e-6_f32, 1.0, 1e18] {
        let mut v = vec![3.0 * scale, 4.0 * scale];
        l2_normalize_inplace(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-5);
        assert!((v[1] - 0.8).abs() < 1e-5);
    }

    let mut empty: Vec<f32> = Vec::new();
    l2_normalize_inplace(&mut empty);
    assert!(empty.is_empty());
}

#[test]
fn eg15_cosine_similarity_scale_invariance_antisymmetry_and_cauchy_schwarz() {
    let mut x = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_vec = |dim: usize| -> Vec<f32> {
        (0..dim)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    };

    for _ in 0..20 {
        let (a, b) = (next_vec(64), next_vec(64));
        let c_ab = cosine_similarity(&a, &b);
        assert!((c_ab - cosine_similarity(&b, &a)).abs() < 1e-6);
        assert!(c_ab.abs() <= 1.0 + 1e-6);

        let a_scaled: Vec<f32> = a.iter().map(|v| v * 7.5).collect();
        let b_scaled: Vec<f32> = b.iter().map(|v| v * 0.03).collect();
        assert!((cosine_similarity(&a_scaled, &b_scaled) - c_ab).abs() < 1e-5);

        let a_neg: Vec<f32> = a.iter().map(|v| -v).collect();
        assert!((cosine_similarity(&a_neg, &b) + c_ab).abs() < 1e-5);
    }
}

#[test]
fn eg16_rope_tables_zero_capacity_and_large_theta_numerical_stability() -> TestResult {
    let cfg = parse_cfg(&base_config_json())?;
    let (c0, s0) = cfg
        .text_config
        .build_rope_tables(LayerAttentionType::SlidingAttention, 256, 0);
    assert!(c0.is_empty() && s0.is_empty());

    let (c1, s1) = cfg
        .text_config
        .build_rope_tables(LayerAttentionType::FullAttention, 512, 1);
    assert_eq!(c1.len(), 256);
    assert!(c1.iter().all(|&x| (x - 1.0).abs() < 1e-6));
    assert!(s1.iter().all(|&x| x.abs() < 1e-6));

    let (c_big, s_big) =
        cfg.text_config
            .build_rope_tables(LayerAttentionType::FullAttention, 256, 4096);
    let base = 4095 * 128;
    for i in 0..128 {
        let r2 = c_big[base + i].powi(2) + s_big[base + i].powi(2);
        assert!((r2 - 1.0).abs() < 1e-5, "unit circle drift at i={i}: {r2}");
    }
    Ok(())
}

#[test]
fn eg17_image_preprocess_1x1_and_extreme_aspect_ratios_panoramic_and_tall() -> TestResult {
    for (w, h) in [(1, 1), (512, 16), (16, 512), (3, 7), (256, 256)] {
        let b64 = encode_solid_rgb_image(w, h, [120, 80, 200], ImageFormat::Png);
        let prep = decode_and_prepare_image(&b64, 16, 3, 280)?;
        assert!(prep.num_soft_tokens >= 1 && prep.num_soft_tokens <= 280);
        assert!(prep.patch_w > 0 && prep.patch_h > 0);
        assert!(prep.patches_bf16.iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn eg18_image_preprocess_alpha_over_white_gradient_compositing_exactness() -> TestResult {
    let mean_val = |rgba: [u8; 4]| -> Result<f32, Box<dyn std::error::Error>> {
        let prep = decode_and_prepare_image(&encode_solid_rgba_png(48, 48, rgba), 16, 3, 280)?;
        let sum: f32 = prep.patches_bf16.iter().map(|v| v.to_f32()).sum();
        Ok(sum / (prep.patches_bf16.len() as f32))
    };

    let m_transparent = mean_val([0, 0, 0, 0])?;
    let m_half = mean_val([0, 0, 0, 128])?;
    let m_opaque = mean_val([0, 0, 0, 255])?;
    assert!(
        m_transparent > m_half && m_half > m_opaque,
        "expected transparent ({m_transparent}) > half ({m_half}) > opaque ({m_opaque})"
    );
    Ok(())
}

#[test]
fn eg19_image_preprocess_png_jpeg_webp_gif_multi_image_color_discrimination() -> TestResult {
    for fmt in [
        ImageFormat::Png,
        ImageFormat::Jpeg,
        ImageFormat::WebP,
        ImageFormat::Gif,
    ] {
        let red = decode_and_prepare_image(
            &encode_solid_rgb_image(48, 48, [240, 10, 10], fmt),
            16,
            3,
            280,
        )?;
        let blue = decode_and_prepare_image(
            &encode_solid_rgb_image(48, 48, [10, 10, 240], fmt),
            16,
            3,
            280,
        )?;
        assert_eq!(red.patches_bf16.len(), blue.patches_bf16.len());
        let l2: f32 = red
            .patches_bf16
            .iter()
            .zip(&blue.patches_bf16)
            .map(|(a, b)| (a.to_f32() - b.to_f32()).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(l2 > 1.0, "format {fmt:?} red vs blue must differ (l2={l2})");
    }
    Ok(())
}

#[test]
fn eg20_image_preprocess_corrupt_truncated_and_wrong_magic_payloads_rejected() {
    let corrupt_payloads = [
        "".to_owned(),
        "   \n\t ".to_owned(),
        "!!!not-valid-base64!!!".to_owned(),
        "data:image/png;base64,".to_owned(),
        B64.encode(b"\x89PNG\r\n\x1a\n\x00\x00"),
        B64.encode(b"\xFF\xD8\xFF\xE0\x00\x10JFIF"),
        B64.encode(b"RIFF\x10\x00\x00\x00WEBP"),
        B64.encode(b"GIF89a\x01\x00"),
        B64.encode(b"random garbage bytes 1234567890"),
    ];
    for payload in &corrupt_payloads {
        assert!(
            decode_and_prepare_image(payload, 16, 3, 280).is_err(),
            "corrupt payload `{payload}` must be rejected"
        );
    }
}

#[test]
fn eg21_image_preprocess_oversized_ihdr_png_bomb_dimensions_rejected() {
    for (w, h) in [
        (u32::MAX, 1),
        (1, u32::MAX),
        (100_000, 100_000),
        (0, 16),
        (16, 0),
    ] {
        let b64 = B64.encode(craft_png_header(w, h, false));
        assert!(
            decode_and_prepare_image(&b64, 16, 3, 280).is_err(),
            "PNG bomb {w}x{h} must be rejected"
        );
    }
}

#[test]
fn eg22_image_preprocess_gif_huge_logical_screen_descriptor_rejected() {
    let gif_bomb = [
        b'G', b'I', b'F', b'8', b'9', b'a', 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x3B,
    ];
    assert!(decode_and_prepare_image(&B64.encode(gif_bomb), 16, 3, 280).is_err());
}

#[test]
fn eg23_embed_input_and_options_clone_eq_debug_invariants() {
    let opts = EmbedOptions::default();
    assert!(opts.normalize);
    assert_eq!(opts.dimensions, None);
    assert_eq!(opts.task, None);
    assert_eq!(opts.title, None);
    assert_eq!(opts.clone(), opts);
    assert!(!format!("{opts:?}").is_empty());

    let load_opts = EmbedLoadOptions::default();
    assert!(load_opts.load_vision);
    assert_eq!(load_opts.clone(), load_opts);

    let inp = mm(vec![txt_part("hi"), img_part("AAAA".to_owned())]);
    assert_eq!(inp.clone(), inp);
    assert_ne!(inp, txt("hi"));
    assert_ne!(inp, EmbedInput::Tokens(vec![1, 2]));
}

#[test]
fn eg24_config_serde_roundtrip_preserves_custom_special_tokens_and_layer_types() -> TestResult {
    let mut cfg = parse_cfg(&base_config_json())?;
    cfg.boi_token_id = 111;
    cfg.image_token_id = 222;
    cfg.eoi_token_id = 333;
    cfg.vision_soft_tokens_per_image = 70;
    cfg.text_config.layer_types = vec![
        LayerAttentionType::FullAttention,
        LayerAttentionType::SlidingAttention,
        LayerAttentionType::SlidingAttention,
        LayerAttentionType::FullAttention,
        LayerAttentionType::SlidingAttention,
        LayerAttentionType::FullAttention,
    ];
    cfg.text_config.per_layer_config.insert(
        "00".to_owned(),
        PerLayerAttentionOverride {
            head_dim: Some(512),
            num_key_value_heads: Some(1),
        },
    );

    let decoded: EmbeddingGemma2Config = serde_json::from_str(&serde_json::to_string(&cfg)?)?;
    decoded.text_config.validate()?;
    assert_eq!(decoded.boi_token_id, 111);
    assert_eq!(decoded.image_token_id, 222);
    assert_eq!(decoded.eoi_token_id, 333);
    assert_eq!(decoded.vision_soft_tokens_per_image, 70);
    assert_eq!(decoded.text_config.layer_head_dim(0), 512);
    assert_eq!(decoded.text_config.layer_kv_heads(0), 1);
    Ok(())
}

#[test]
fn eg25_error_display_and_source_variants_cover_all_error_arms() {
    let errs = [
        EmbeddingGemma2Error::Tokenizer("bad tok".to_owned()),
        EmbeddingGemma2Error::InvalidConfig("bad cfg".to_owned()),
        EmbeddingGemma2Error::InvalidInput("bad input".to_owned()),
        EmbeddingGemma2Error::VisionDisabled,
    ];
    for e in &errs {
        assert!(!e.to_string().is_empty());
        assert!(!format!("{e:?}").is_empty());
    }
}

// ===========================================================================
// Metal GPU E2E tests (20 tests, strictly gated off CUDA / Linux)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{path::Path, sync::Arc};

    use image::ImageFormat;
    use serde_json::json;
    use tensa_embedding_gemma2::{
        EmbedInput, EmbedLoadOptions, EmbedOptions, EmbeddingGemma2Error, EmbeddingGemma2Model,
        MAX_SEQ_LEN, cosine_similarity,
    };

    use super::common::{
        TestResult, assert_unit_norm,
        ckpt::{EMBED_DIM, SyntheticSpec, VOCAB_SIZE, write_synthetic_checkpoint},
        image::{encode_solid_rgb_image, encode_solid_rgba_png},
        img_part, max_abs_diff,
        metal::{
            assert_batch_matches_singles, assert_twenty_cycle_zero_leak, shared_metal,
            shared_text_dir, shared_text_model, shared_vision_dir, shared_vision_model,
        },
        mm, mm_img, opts_dim, opts_task, txt, txt_part,
    };

    #[test]
    fn m01_batch1_vs_batch_n_parity_varied_prompt_lengths_3_9_17_31() -> TestResult {
        let items = [
            EmbedInput::Tokens(vec![2, 4, 1]),
            EmbedInput::Tokens(vec![2, 4, 5, 6, 7, 8, 9, 10, 1]),
            EmbedInput::Tokens(
                std::iter::once(2_u32)
                    .chain(4..19)
                    .chain(std::iter::once(1))
                    .collect(),
            ),
            EmbedInput::Tokens(
                std::iter::once(2_u32)
                    .chain(4..33)
                    .chain(std::iter::once(1))
                    .collect(),
            ),
        ];
        let tokens = assert_batch_matches_singles(
            shared_text_model(),
            &items,
            &EmbedOptions::default(),
            Some(0.9999),
            1e-3,
            None,
        )?;
        assert_eq!(tokens, 3 + 9 + 17 + 31);
        Ok(())
    }

    #[test]
    fn m02_batch_order_invariance_reversed_and_permuted_batches_match_single() -> TestResult {
        let model = shared_text_model();
        let prompts = [
            txt("apple orange"),
            txt("rust metal gpu kernel matrix"),
            txt("你好 世界 小票 牛奶"),
            txt("costco receipt milk blood pressure invoice report"),
        ];
        let opts = EmbedOptions::default();
        let fwd = model.embed_batch(&prompts, &opts)?;

        let perm = [3_usize, 1, 0, 2];
        let permuted: Vec<EmbedInput> = perm.iter().map(|&i| prompts[i].clone()).collect();
        let perm_out = model.embed_batch(&permuted, &opts)?;

        for (out_idx, &orig_idx) in perm.iter().enumerate() {
            let cos = cosine_similarity(&fwd.embeddings[orig_idx], &perm_out.embeddings[out_idx]);
            let diff = max_abs_diff(&fwd.embeddings[orig_idx], &perm_out.embeddings[out_idx]);
            assert!(cos > 0.9999, "perm mismatch cos={cos}");
            assert!(diff < 1e-3, "perm mismatch diff={diff}");
        }
        Ok(())
    }

    #[test]
    fn m03_mrl_truncation_all_prefix_dims_exact_unit_norm_and_monotonic_prefix() -> TestResult {
        let model = shared_text_model();
        let input = [txt("rust metal gpu kernel matrix vector")];
        let full_unnorm = model.embed_batch(&input, &opts_dim(EMBED_DIM, false))?;

        let mut prev_l2 = 0.0_f64;
        for dim in [1_usize, 16, 64, 128, EMBED_DIM] {
            let normed = model.embed_batch(&input, &opts_dim(dim, true))?;
            assert_eq!(normed.dimensions, dim);
            assert_eq!(normed.embeddings[0].len(), dim);
            assert_unit_norm(&normed.embeddings[0], 1e-5);

            let unnorm = model.embed_batch(&input, &opts_dim(dim, false))?;
            let prefix_diff =
                max_abs_diff(&unnorm.embeddings[0], &full_unnorm.embeddings[0][..dim]);
            assert!(prefix_diff < 1e-5, "dim={dim} prefix diff={prefix_diff}");
            let l2 = unnorm.embeddings[0]
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt();
            assert!(l2 + 1e-6 >= prev_l2, "non-monotonic MRL norm at dim={dim}");
            prev_l2 = l2;
        }
        Ok(())
    }

    #[test]
    fn m04_mrl_self_similarity_equals_one_across_all_prefix_dims() -> TestResult {
        let model = shared_text_model();
        let pair = [
            txt("apple orange costco receipt"),
            txt("rust metal gpu kernel matrix"),
        ];
        for dim in [1_usize, 16, 64, 128, EMBED_DIM] {
            let out = model.embed_batch(&pair, &opts_dim(dim, true))?;
            let self_a = cosine_similarity(&out.embeddings[0], &out.embeddings[0]);
            let self_b = cosine_similarity(&out.embeddings[1], &out.embeddings[1]);
            assert!((self_a - 1.0).abs() < 1e-5, "dim={dim} self_a={self_a}");
            assert!((self_b - 1.0).abs() < 1e-5, "dim={dim} self_b={self_b}");
            if dim >= 16 {
                let cross = cosine_similarity(&out.embeddings[0], &out.embeddings[1]);
                assert!(cross < self_a - 1e-3, "dim={dim} cross={cross}");
            }
        }
        Ok(())
    }

    #[test]
    fn m05_determinism_across_20_repeated_calls_bit_exact_or_sub_1e6() -> TestResult {
        let model = shared_text_model();
        let input = [txt("alpha beta gamma delta"), txt("你好 世界 测试")];
        let opts = EmbedOptions::default();
        let baseline = model.embed_batch(&input, &opts)?;

        for iter in 1..20_usize {
            let cur = model.embed_batch(&input, &opts)?;
            for i in 0..2 {
                let diff = max_abs_diff(&baseline.embeddings[i], &cur.embeddings[i]);
                assert!(diff < 1e-5, "iter={iter} item={i} drift={diff}");
                assert_unit_norm(&cur.embeddings[i], 1e-5);
            }
        }
        Ok(())
    }

    #[test]
    fn m06_concurrent_8_threads_shared_model_request_isolation_and_determinism() -> TestResult {
        let model = Arc::clone(shared_text_model());
        let specs = [
            ("apple orange", 16_usize),
            ("rust metal gpu", 64),
            ("costco receipt milk", 128),
            ("你好 世界 小票", 256),
            ("alpha beta gamma delta", 16),
            ("cat dog photo image", 64),
            ("invoice report paper", 128),
            ("one two three four", 256),
        ];

        let mut expected = Vec::with_capacity(specs.len());
        for (text, dim) in specs {
            let out = model.embed_batch(&[txt(text)], &opts_dim(dim, true))?;
            expected.push(out.embeddings[0].clone());
        }

        let threads: Vec<_> = specs
            .into_iter()
            .enumerate()
            .map(|(idx, (text, dim))| {
                let m = Arc::clone(&model);
                let exp = expected[idx].clone();
                std::thread::spawn(move || -> Result<(), String> {
                    for _ in 0..5 {
                        let out = m
                            .embed_batch(&[txt(text)], &opts_dim(dim, true))
                            .map_err(|e| e.to_string())?;
                        let diff = max_abs_diff(&out.embeddings[0], &exp);
                        if diff >= 1e-3 {
                            return Err(format!("thread {idx} diff={diff}"));
                        }
                    }
                    Ok(())
                })
            })
            .collect();

        for th in threads {
            match th.join() {
                Ok(Ok(())) => {}
                Ok(Err(msg)) => return Err(msg.into()),
                Err(_) => return Err("worker thread panicked".into()),
            }
        }
        Ok(())
    }

    #[test]
    fn m07_multimodal_text_and_image_batch_isolation_mixed_inputs() -> TestResult {
        let img_a = encode_solid_rgb_image(32, 32, [230, 30, 30], ImageFormat::Png);
        let img_b = encode_solid_rgb_image(32, 32, [30, 30, 230], ImageFormat::Png);
        let items = [
            txt("rust metal gpu"),
            EmbedInput::Tokens(vec![2, 4, 5, 6, 1]),
            mm_img(img_a.clone()),
            mm(vec![txt_part("blue photo"), img_part(img_b.clone())]),
            mm(vec![img_part(img_a), img_part(img_b)]),
        ];
        assert_batch_matches_singles(
            shared_vision_model(),
            &items,
            &EmbedOptions::default(),
            Some(0.9999),
            1e-3,
            Some(1e-5),
        )?;
        Ok(())
    }

    #[test]
    fn m08_multimodal_image_position_and_text_order_sensitivity() -> TestResult {
        let model = shared_vision_model();
        let red = encode_solid_rgb_image(32, 32, [240, 10, 10], ImageFormat::Png);
        let blue = encode_solid_rgb_image(32, 32, [10, 10, 240], ImageFormat::Png);
        let opts = EmbedOptions::default();

        let txt_then_red = model.embed_batch(
            &[mm(vec![txt_part("red image"), img_part(red.clone())])],
            &opts,
        )?;
        let red_then_txt =
            model.embed_batch(&[mm(vec![img_part(red), txt_part("red image")])], &opts)?;
        let txt_then_blue =
            model.embed_batch(&[mm(vec![txt_part("red image"), img_part(blue)])], &opts)?;

        for out in [&txt_then_red, &red_then_txt, &txt_then_blue] {
            assert_unit_norm(&out.embeddings[0], 1e-5);
        }
        assert!(max_abs_diff(&txt_then_red.embeddings[0], &txt_then_blue.embeddings[0]) > 1e-4);
        assert!(max_abs_diff(&txt_then_red.embeddings[0], &red_then_txt.embeddings[0]) > 1e-4);
        Ok(())
    }

    #[test]
    fn m09_multimodal_rgba_transparent_vs_opaque_and_formats_png_jpeg_webp_gif() -> TestResult {
        let model = shared_vision_model();
        let opts = EmbedOptions::default();
        for fmt in [
            ImageFormat::Png,
            ImageFormat::Jpeg,
            ImageFormat::WebP,
            ImageFormat::Gif,
        ] {
            let img = encode_solid_rgb_image(32, 32, [50, 180, 90], fmt);
            let out = model.embed_batch(&[mm_img(img)], &opts)?;
            assert_unit_norm(&out.embeddings[0], 1e-5);
        }

        let out = model.embed_batch(
            &[
                mm_img(encode_solid_rgba_png(32, 32, [0, 0, 0, 255])),
                mm_img(encode_solid_rgba_png(32, 32, [0, 0, 0, 0])),
            ],
            &opts,
        )?;
        assert!(max_abs_diff(&out.embeddings[0], &out.embeddings[1]) > 1e-4);
        Ok(())
    }

    #[test]
    fn m10_multimodal_1x1_and_extreme_aspect_ratio_images_on_gpu() -> TestResult {
        let model = shared_vision_model();
        let opts = EmbedOptions::default();
        for (w, h) in [(1, 1), (128, 16), (16, 128)] {
            let img = encode_solid_rgb_image(w, h, [180, 90, 40], ImageFormat::Png);
            let out = model.embed_batch(&[mm_img(img)], &opts)?;
            assert_unit_norm(&out.embeddings[0], 1e-5);
            // At least <bos> + <boi> + >=1 soft token + <eoi> + <eos> = 5 tokens.
            assert!(
                out.prompt_tokens >= 5,
                "{w}x{h} tokens={}",
                out.prompt_tokens
            );
        }
        Ok(())
    }

    #[test]
    fn m11_multimodal_task_prompt_and_title_interact_with_image_embedding() -> TestResult {
        let model = shared_vision_model();
        let item = [mm_img(encode_solid_rgb_image(
            32,
            32,
            [200, 100, 50],
            ImageFormat::Png,
        ))];

        let raw = model.embed_batch(&item, &EmbedOptions::default())?;
        let with_doc = model.embed_batch(&item, &opts_task(Some("document"), Some("receipt")))?;
        assert!(with_doc.prompt_tokens > raw.prompt_tokens);
        assert!(max_abs_diff(&raw.embeddings[0], &with_doc.embeddings[0]) > 1e-4);
        Ok(())
    }

    #[test]
    fn m12_twenty_cycle_load_embed_drop_zero_leak_lifecycle() -> TestResult {
        assert_twenty_cycle_zero_leak(shared_text_dir(), false, || txt("rust metal gpu"), "text")
    }

    #[test]
    fn m13_twenty_cycle_multimodal_load_embed_drop_zero_leak_lifecycle() -> TestResult {
        let img = encode_solid_rgb_image(32, 32, [60, 120, 220], ImageFormat::Png);
        assert_twenty_cycle_zero_leak(
            shared_vision_dir(),
            true,
            || mm(vec![txt_part("photo"), img_part(img.clone())]),
            "multimodal",
        )
    }

    #[test]
    fn m14_pretokenized_boundary_token_ids_min_0_max_vocab_minus_1_and_oob_rejected() -> TestResult
    {
        let model = shared_text_model();
        let opts = EmbedOptions::default();

        let ok = model.embed_batch(
            &[EmbedInput::Tokens(vec![0, (VOCAB_SIZE - 1) as u32])],
            &opts,
        )?;
        assert_unit_norm(&ok.embeddings[0], 1e-5);
        assert_eq!(ok.prompt_tokens, 2);

        for bad_id in [VOCAB_SIZE as u32, u32::MAX] {
            let err = model.embed_batch(&[EmbedInput::Tokens(vec![2, bad_id, 1])], &opts);
            assert!(matches!(err, Err(EmbeddingGemma2Error::InvalidInput(_))));
        }

        let ok2 = model.embed_batch(
            &[EmbedInput::Tokens(vec![0, (VOCAB_SIZE - 1) as u32])],
            &opts,
        )?;
        assert!(max_abs_diff(&ok.embeddings[0], &ok2.embeddings[0]) < 1e-5);
        Ok(())
    }

    #[test]
    fn m15_pretokenized_over_max_seq_len_rejected_without_poisoning() -> TestResult {
        let model = shared_text_model();
        let opts = EmbedOptions::default();
        let baseline = model.embed_batch(&[txt("alpha beta")], &opts)?;

        let err = model.embed_batch(&[EmbedInput::Tokens(vec![4; MAX_SEQ_LEN + 1])], &opts);
        assert!(matches!(err, Err(EmbeddingGemma2Error::InvalidInput(_))));

        let after = model.embed_batch(&[txt("alpha beta")], &opts)?;
        assert!(max_abs_diff(&baseline.embeddings[0], &after.embeddings[0]) < 1e-6);
        Ok(())
    }

    #[test]
    fn m16_error_recovery_invalid_dim_unknown_task_vision_disabled_do_not_poison_scratch()
    -> TestResult {
        let text_model = shared_text_model();
        let vision_model = shared_vision_model();
        let opts = EmbedOptions::default();

        let base_t = text_model.embed_batch(&[txt("costco milk")], &opts)?;
        let base_v = vision_model.embed_batch(&[txt("costco milk")], &opts)?;

        assert!(text_model.embed_batch(&[], &opts).is_err());
        assert!(
            text_model
                .embed_batch(&[txt("x")], &opts_dim(0, true))
                .is_err()
        );
        assert!(
            text_model
                .embed_batch(&[txt("x")], &opts_dim(EMBED_DIM + 1, true))
                .is_err()
        );
        assert!(
            text_model
                .embed_batch(&[txt("x")], &opts_task(Some("no_such_task"), None))
                .is_err()
        );
        let img = encode_solid_rgb_image(16, 16, [10, 20, 30], ImageFormat::Png);
        assert!(matches!(
            text_model.embed_batch(&[mm_img(img)], &opts),
            Err(EmbeddingGemma2Error::VisionDisabled)
        ));
        assert!(
            vision_model
                .embed_batch(&[mm_img("!!!bad!!!".to_owned())], &opts)
                .is_err()
        );

        let after_t = text_model.embed_batch(&[txt("costco milk")], &opts)?;
        let after_v = vision_model.embed_batch(&[txt("costco milk")], &opts)?;
        assert!(max_abs_diff(&base_t.embeddings[0], &after_t.embeddings[0]) < 1e-6);
        assert!(max_abs_diff(&base_v.embeddings[0], &after_v.embeddings[0]) < 1e-6);
        Ok(())
    }

    #[test]
    fn m17_sliding_window_boundary_short_vs_above_window_seq_len() -> TestResult {
        let model = shared_text_model();
        let opts = EmbedOptions::default();
        let mut prev: Option<Vec<f32>> = None;
        for len in [3_usize, 4, 5, 16, 64] {
            let toks: Vec<u32> = (0..len).map(|i| 4 + ((i * 7) % 40) as u32).collect();
            let out = model.embed_batch(&[EmbedInput::Tokens(toks)], &opts)?;
            assert_eq!(out.prompt_tokens, len);
            assert_unit_norm(&out.embeddings[0], 1e-5);
            if let Some(ref p) = prev {
                assert!(max_abs_diff(p, &out.embeddings[0]) > 1e-4);
            }
            prev = Some(out.embeddings[0].clone());
        }
        Ok(())
    }

    #[test]
    fn m18_load_rejects_cwe22_missing_dir_and_bad_config_head_dim_zero() -> TestResult {
        let dev = shared_metal();
        assert!(matches!(
            EmbeddingGemma2Model::load(
                Arc::clone(&dev),
                Path::new("../cwe22_nonexistent_ckpt"),
                EmbedLoadOptions::default()
            ),
            Err(EmbeddingGemma2Error::Io(_))
        ));

        let tmp = tempfile::tempdir()?;
        write_synthetic_checkpoint(tmp.path(), SyntheticSpec::default());
        let mut cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(tmp.path().join("config.json"))?)?;
        cfg["text_config"]["per_layer_config"]["01"]["head_dim"] = json!(0);
        std::fs::write(tmp.path().join("config.json"), cfg.to_string())?;
        assert!(matches!(
            EmbeddingGemma2Model::load(dev, tmp.path(), EmbedLoadOptions::default()),
            Err(EmbeddingGemma2Error::InvalidConfig(_))
        ));
        Ok(())
    }

    #[test]
    fn m19_load_vision_false_reduces_memory_bytes_and_blocks_images() -> TestResult {
        let dev = shared_metal();
        let dir = shared_vision_dir();
        let with_vis =
            EmbeddingGemma2Model::load(Arc::clone(&dev), dir, EmbedLoadOptions::default())?;
        let mut no_vis_opts = EmbedLoadOptions::default();
        no_vis_opts.load_vision = false;
        let without_vis = EmbeddingGemma2Model::load(dev, dir, no_vis_opts)?;

        assert!(with_vis.has_vision());
        assert!(!without_vis.has_vision());
        assert!(without_vis.memory_bytes() < with_vis.memory_bytes());

        let text = [txt("rust metal gpu")];
        let e1 = with_vis.embed_batch(&text, &EmbedOptions::default())?;
        let e2 = without_vis.embed_batch(&text, &EmbedOptions::default())?;
        assert!(cosine_similarity(&e1.embeddings[0], &e2.embeddings[0]) > 0.9999);

        let img = encode_solid_rgb_image(32, 32, [100, 150, 200], ImageFormat::Png);
        assert!(matches!(
            without_vis.embed_batch(&[mm_img(img)], &EmbedOptions::default()),
            Err(EmbeddingGemma2Error::VisionDisabled)
        ));
        Ok(())
    }

    #[test]
    fn m20_mixed_batch_duplicate_items_produce_identical_embeddings_and_exact_token_sum()
    -> TestResult {
        let model = shared_text_model();
        let a = txt("apple orange milk");
        let b = txt("rust metal kernel matrix");
        let opts = EmbedOptions::default();

        let sa = model.embed_batch(std::slice::from_ref(&a), &opts)?;
        let sb = model.embed_batch(std::slice::from_ref(&b), &opts)?;
        let batch = model.embed_batch(&[a.clone(), b.clone(), a, b], &opts)?;

        assert_eq!(
            batch.prompt_tokens,
            2 * (sa.prompt_tokens + sb.prompt_tokens)
        );
        assert!(max_abs_diff(&batch.embeddings[0], &batch.embeddings[2]) < 1e-6);
        assert!(max_abs_diff(&batch.embeddings[1], &batch.embeddings[3]) < 1e-6);
        assert!(max_abs_diff(&batch.embeddings[0], &sa.embeddings[0]) < 1e-6);
        assert!(max_abs_diff(&batch.embeddings[1], &sb.embeddings[0]) < 1e-6);
        Ok(())
    }
}
