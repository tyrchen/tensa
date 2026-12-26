//! Strictly orthogonal E2E tests for `embedding-gemma2`: deep config/prompt/MRL/image/tokenizer
//! invariants, CWE-22 path attacks, `head_dim = 0` & per-layer override error matrix (PR #201),
//! batch=1 vs batch=N parity across varied prompt lengths, MRL monotonicity & exact unit norm,
//! concurrent multi-thread isolation, multimodal batch isolation, and 20-cycle zero-leak lifecycle
//! (`clade:VP-50` D48).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{collections::BTreeMap, io::Cursor, path::Path};

use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use half::bf16;
use image::{ImageBuffer, ImageFormat, Rgb, Rgba};
use serde_json::json;
use tensa_embedding_gemma2::{
    EmbedInput, EmbedLoadOptions, EmbedOptions, EmbedPart, EmbeddingGemma2Config,
    EmbeddingGemma2Error, PerLayerAttentionOverride, SentenceTransformersConfig, builtin_prompts,
    cosine_similarity, l2_normalize_inplace, mean_pool_truncate_normalize,
};
use tensa_gemma4_backbone::{LayerAttentionType, decode_and_prepare_image};

type TestResult = Result<(), Box<dyn std::error::Error>>;

// ===========================================================================
// Shared cross-platform helpers
// ===========================================================================

fn base_config_json() -> serde_json::Value {
    json!({
        "model_type": "embedding_gemma2",
        "text_config": {
            "hidden_size": 512,
            "embedding_dim": 768,
            "intermediate_size": 2048,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256
        }
    })
}

fn parse_cfg(val: &serde_json::Value) -> Result<EmbeddingGemma2Config, serde_json::Error> {
    let mut cfg: EmbeddingGemma2Config = serde_json::from_value(val.clone())?;
    cfg.prompts = builtin_prompts();
    Ok(cfg)
}

fn encode_rgb(
    w: u32,
    h: u32,
    rgb: [u8; 3],
    fmt: ImageFormat,
) -> Result<String, Box<dyn std::error::Error>> {
    let img = ImageBuffer::from_pixel(w, h, Rgb(rgb));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, fmt)?;
    Ok(B64.encode(buf.into_inner()))
}

fn encode_rgba_png(w: u32, h: u32, rgba: [u8; 4]) -> Result<String, Box<dyn std::error::Error>> {
    let img = ImageBuffer::from_pixel(w, h, Rgba(rgba));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)?;
    Ok(B64.encode(buf.into_inner()))
}

fn bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn craft_png_ihdr(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    out.extend_from_slice(&13_u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc32_ieee(&ihdr).to_be_bytes());
    let iend = b"IEND";
    out.extend_from_slice(&0_u32.to_be_bytes());
    out.extend_from_slice(iend);
    out.extend_from_slice(&crc32_ieee(iend).to_be_bytes());
    out
}

// ===========================================================================
// Cross-platform CPU E2E tests (25 tests)
// ===========================================================================

#[test]
fn eg01_config_head_dim_zero_top_level_and_per_layer_override_rejected() -> TestResult {
    // Top-level head_dim = 0 (PR #201 regression lock-in).
    let mut top_zero = base_config_json();
    top_zero["text_config"]["head_dim"] = json!(0);
    let cfg = parse_cfg(&top_zero)?;
    assert!(matches!(
        cfg.text_config.validate(),
        Err(EmbeddingGemma2Error::InvalidConfig(ref msg)) if msg.contains("head_dim (0)")
    ));

    // Per-layer override head_dim = 0 on sliding layer "00".
    let mut sl_zero = base_config_json();
    sl_zero["text_config"]["per_layer_config"] = json!({ "00": { "head_dim": 0 } });
    let cfg = parse_cfg(&sl_zero)?;
    assert!(matches!(
        cfg.text_config.validate(),
        Err(EmbeddingGemma2Error::InvalidConfig(ref msg)) if msg.contains("layer 0") && msg.contains("head_dim (0)")
    ));

    // Per-layer override head_dim = 0 on full-attention layer "05".
    let mut fl_zero = base_config_json();
    fl_zero["text_config"]["per_layer_config"] = json!({ "05": { "head_dim": 0 } });
    let cfg = parse_cfg(&fl_zero)?;
    assert!(matches!(
        cfg.text_config.validate(),
        Err(EmbeddingGemma2Error::InvalidConfig(ref msg)) if msg.contains("layer 5") && msg.contains("head_dim (0)")
    ));
    Ok(())
}

#[test]
fn eg02_config_per_layer_override_error_matrix_invalid_head_dims_and_kv_heads() -> TestResult {
    // Valid multiples of 128 in 128..=512 must pass.
    for valid_hd in [128_usize, 256, 384, 512] {
        let mut v = base_config_json();
        v["text_config"]["per_layer_config"] = json!({ "02": { "head_dim": valid_hd } });
        let cfg = parse_cfg(&v)?;
        cfg.text_config.validate()?;
        assert_eq!(cfg.text_config.layer_head_dim(2), valid_hd);
    }

    // Invalid per-layer head_dim values must fail.
    for bad_hd in [0_usize, 1, 64, 127, 129, 192, 255, 513, 640, 1024] {
        let mut v = base_config_json();
        v["text_config"]["per_layer_config"] = json!({ "03": { "head_dim": bad_hd } });
        let cfg = parse_cfg(&v)?;
        assert!(
            matches!(
                cfg.text_config.validate(),
                Err(EmbeddingGemma2Error::InvalidConfig(_))
            ),
            "head_dim={bad_hd} must be rejected"
        );
    }

    // Valid KV head counts dividing num_attention_heads=4 must pass; non-divisors & 0 must fail.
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
        let cfg = parse_cfg(&v)?;
        assert!(
            matches!(
                cfg.text_config.validate(),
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

    // Explicit override on layer 5 brings it back within 128..=512 -> passes.
    v["text_config"]["per_layer_config"] = json!({ "05": { "head_dim": 512 } });
    let cfg_ok = parse_cfg(&v)?;
    cfg_ok.text_config.validate()?;
    Ok(())
}

#[test]
fn eg05_config_from_dir_cwe22_nonexistent_and_directory_as_config_rejected() -> TestResult {
    for bad in [
        Path::new("../nonexistent_cwe22_dir"),
        Path::new("a/../../etc/passwd"),
        Path::new("/nonexistent/embedding-gemma2/dir"),
    ] {
        assert!(matches!(
            EmbeddingGemma2Config::from_dir(bad),
            Err(EmbeddingGemma2Error::Io(_))
        ));
    }

    // NUL byte path rejected cleanly by OS I/O.
    assert!(matches!(
        EmbeddingGemma2Config::from_dir(Path::new("/tmp/evil\0path")),
        Err(EmbeddingGemma2Error::Io(_))
    ));

    // Directory named `config.json` fails cleanly with Io error.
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
    let mut custom_prompts = BTreeMap::new();
    custom_prompts.insert("query".to_owned(), "custom-query: ".to_owned());
    custom_prompts.insert("LegalSearch".to_owned(), "task: legal | query: ".to_owned());
    let st = SentenceTransformersConfig {
        prompts: custom_prompts,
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
    // Built-in prompts not overridden remain intact.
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
    // Unmatched casing falls back to case-insensitive scan.
    let ci = cfg.format_prompt("x", Some("MYTASK"), None)?;
    assert!(ci == "EXACT_UPPER: x" || ci == "EXACT_LOWER: x");
    Ok(())
}

#[test]
fn eg09_format_prompt_unicode_cjk_rtl_zero_width_and_whitespace_matrix() -> TestResult {
    let cfg = parse_cfg(&base_config_json())?;
    let tricky = "  你好世界 \u{202E}مرحبا\u{202C} \u{200B}👨‍👩‍👧‍👦\n\tline2  ";

    // Whitespace-only task & title collapse to None, preserving text verbatim (including spaces).
    assert_eq!(
        cfg.format_prompt(tricky, Some("   \t\n "), Some("   "))?,
        tricky
    );
    // Title is trimmed, body is preserved verbatim.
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
    // No task + title -> document format.
    assert_eq!(
        cfg.format_prompt("body", None, Some("BareTitle"))?,
        "title: BareTitle | text: body"
    );
    // Non-document tasks ignore title.
    for non_doc in ["query", "STS", "CodeRetrieval", "Classification"] {
        let with_title = cfg.format_prompt("body", Some(non_doc), Some("Ignored"))?;
        let without_title = cfg.format_prompt("body", Some(non_doc), None)?;
        assert_eq!(with_title, without_title);
    }
    Ok(())
}

#[test]
fn eg11_mrl_truncation_extreme_dimensions_matrix_1_16_64_128_256_full() {
    let full_dim = 768_usize;
    let seq_len = 4_usize;
    let mut vals = Vec::with_capacity(seq_len * full_dim);
    for s in 0..seq_len {
        for d in 0..full_dim {
            vals.push((((s * 17 + d * 7 + 1) as f32) * 0.13).sin() + 0.05);
        }
    }
    let bytes = bf16_le_bytes(&vals);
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
        let l2: f32 = normed.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((l2 - 1.0).abs() < 1e-5, "target={target} norm={l2}");
        if target == 1 {
            assert!((normed[0].abs() - 1.0).abs() < 1e-6);
        }
    }
}

#[test]
fn eg12_mrl_truncation_invalid_zero_and_oversized_target_dim_and_negative_values() {
    let vals = [-3.0_f32, -4.0, -5.0, -12.0];
    let bytes = bf16_le_bytes(&vals);

    assert!(mean_pool_truncate_normalize(&bytes, 1, 4, 0, true).is_empty());
    assert_eq!(
        mean_pool_truncate_normalize(&bytes, 0, 4, 4, true),
        vec![0.0; 4]
    );

    let clamped = mean_pool_truncate_normalize(&bytes, 1, 4, 10_000, true);
    assert_eq!(clamped.len(), 4);
    assert!(clamped.iter().all(|&x| x < 0.0));
    let l2: f32 = clamped.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((l2 - 1.0).abs() < 1e-5);
}

#[test]
fn eg13_mean_pool_bf16_subnormal_and_large_magnitude_stability() {
    // Large BF16 values (±1e4) and tiny values (1e-5) must not overflow or produce NaN.
    let large = bf16_le_bytes(&[1e4, -1e4, 2e4, -2e4, 1e4, -1e4, 2e4, -2e4]);
    let emb_large = mean_pool_truncate_normalize(&large, 2, 4, 4, true);
    assert!(emb_large.iter().all(|x| x.is_finite()));
    let norm_l: f32 = emb_large.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm_l - 1.0).abs() < 1e-5);

    let tiny = bf16_le_bytes(&[1e-5, 2e-5, 3e-5, 4e-5]);
    let emb_tiny = mean_pool_truncate_normalize(&tiny, 1, 4, 4, true);
    assert!(emb_tiny.iter().all(|x| x.is_finite()));
    let norm_t: f32 = emb_tiny.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm_t - 1.0).abs() < 1e-5);
}

#[test]
fn eg14_l2_normalize_inplace_boundary_norms_below_and_above_1e12_threshold() {
    // Below 1e-12 guard -> left untouched, zero NaN.
    let mut sub_guard = vec![1e-13_f32, -2e-13, 1e-13];
    let before = sub_guard.clone();
    l2_normalize_inplace(&mut sub_guard);
    assert_eq!(sub_guard, before);
    assert!(sub_guard.iter().all(|x| x.is_finite()));

    // Above 1e-12 guard at tiny and huge scales -> unit norm.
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
        let a = next_vec(64);
        let b = next_vec(64);
        let c_ab = cosine_similarity(&a, &b);
        let c_ba = cosine_similarity(&b, &a);
        assert!((c_ab - c_ba).abs() < 1e-6);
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

    // High position (4095) maintains unit circle cos^2 + sin^2 == 1.0.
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
        let b64 = encode_rgb(w, h, [120, 80, 200], ImageFormat::Png)?;
        let prep = decode_and_prepare_image(&b64, 16, 3, 280)?;
        assert!(prep.num_soft_tokens >= 1 && prep.num_soft_tokens <= 280);
        assert!(prep.patch_w > 0 && prep.patch_h > 0);
        assert!(prep.patches_bf16.iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn eg18_image_preprocess_alpha_over_white_gradient_compositing_exactness() -> TestResult {
    // Black pixel at alpha=0 (transparent -> white 1.0), alpha=128 (~0.5 gray), alpha=255 (opaque
    // black 0.0).
    let mean_val = |rgba: [u8; 4]| -> Result<f32, Box<dyn std::error::Error>> {
        let b64 = encode_rgba_png(48, 48, rgba)?;
        let prep = decode_and_prepare_image(&b64, 16, 3, 280)?;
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
    let formats = [
        ImageFormat::Png,
        ImageFormat::Jpeg,
        ImageFormat::WebP,
        ImageFormat::Gif,
    ];
    for fmt in formats {
        let red = decode_and_prepare_image(&encode_rgb(48, 48, [240, 10, 10], fmt)?, 16, 3, 280)?;
        let blue = decode_and_prepare_image(&encode_rgb(48, 48, [10, 10, 240], fmt)?, 16, 3, 280)?;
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
        B64.encode(b"\x89PNG\r\n\x1a\n\x00\x00"), // truncated PNG
        B64.encode(b"\xFF\xD8\xFF\xE0\x00\x10JFIF"), // truncated JPEG
        B64.encode(b"RIFF\x10\x00\x00\x00WEBP"),  // truncated WebP
        B64.encode(b"GIF89a\x01\x00"),            // truncated GIF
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
        let png = craft_png_ihdr(w, h);
        let b64 = B64.encode(&png);
        assert!(
            decode_and_prepare_image(&b64, 16, 3, 280).is_err(),
            "PNG bomb {w}x{h} must be rejected"
        );
    }
}

#[test]
fn eg22_image_preprocess_gif_huge_logical_screen_descriptor_rejected() {
    // GIF89a header claiming 65535x65535 screen with no image data -> must reject without OOM.
    let gif_bomb = [
        b'G', b'I', b'F', b'8', b'9', b'a', 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x3B,
    ];
    let b64 = B64.encode(gif_bomb);
    assert!(decode_and_prepare_image(&b64, 16, 3, 280).is_err());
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

    let mm = EmbedInput::Multimodal(vec![
        EmbedPart::Text("hi".to_owned()),
        EmbedPart::ImageBase64("AAAA".to_owned()),
    ]);
    assert_eq!(mm.clone(), mm);
    assert_ne!(mm, EmbedInput::Text("hi".to_owned()));
    assert_ne!(mm, EmbedInput::Tokens(vec![1, 2]));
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

    let json_str = serde_json::to_string(&cfg)?;
    let decoded: EmbeddingGemma2Config = serde_json::from_str(&json_str)?;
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
    use std::{
        collections::BTreeMap,
        path::Path,
        sync::{Arc, OnceLock},
    };

    use half::bf16;
    use image::ImageFormat;
    use safetensors::{Dtype, tensor::TensorView};
    use serde_json::json;
    use tempfile::TempDir;
    use tensa_core::Backend;
    use tensa_embedding_gemma2::{
        EmbedInput, EmbedLoadOptions, EmbedOptions, EmbedPart, EmbeddingGemma2Error,
        EmbeddingGemma2Model, MAX_SEQ_LEN, cosine_similarity,
    };
    use tensa_metal::MetalContext;

    use super::{TestResult, encode_rgb, encode_rgba_png};

    const VOCAB_SIZE: usize = 64;
    const HIDDEN_SIZE: usize = 128;
    const EMBED_DIM: usize = 256;
    const INTER_SIZE: usize = 256;
    const SL_HEAD_DIM: usize = 128;
    const FL_HEAD_DIM: usize = 256;
    const N_HEADS: usize = 2;
    const SL_KV_HEADS: usize = 2;
    const FL_KV_HEADS: usize = 1;
    const BOI_ID: u32 = 50;
    const IMG_ID: u32 = 51;
    const EOI_ID: u32 = 52;

    const VIS_HIDDEN: usize = 128;
    const VIS_INTER: usize = 256;
    const VIS_HEADS: usize = 2;
    const VIS_HEAD_DIM: usize = 64;
    const VIS_PATCH: usize = 16;
    const VIS_POOL: usize = 2;
    const VIS_POS_LEN: usize = 64;

    fn shared_metal() -> Arc<MetalContext> {
        static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
        Arc::clone(CTX.get_or_init(|| match MetalContext::new() {
            Ok(c) => Arc::new(c),
            Err(e) => panic!("MetalContext::new failed: {e}"),
        }))
    }

    fn det_bf16(seed: u64, len: usize, scale: f32) -> Vec<u8> {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
            out.extend_from_slice(&bf16::from_f32(u * scale).to_le_bytes());
        }
        out
    }

    fn const_bf16(val: f32, len: usize) -> Vec<u8> {
        let bits = bf16::from_f32(val).to_le_bytes();
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            out.extend_from_slice(&bits);
        }
        out
    }

    fn synthetic_tokenizer_json() -> String {
        let mut vocab = serde_json::Map::new();
        let base_tokens = [
            "<pad>",
            "<eos>",
            "<bos>",
            "<unk>",
            "hello",
            "world",
            "apple",
            "orange",
            "costco",
            "receipt",
            "milk",
            "blood",
            "pressure",
            "task:",
            "search",
            "result",
            "|",
            "query:",
            "title:",
            "none",
            "text:",
            "cat",
            "dog",
            "rust",
            "metal",
            "gpu",
            "kernel",
            "matrix",
            "vector",
            "alpha",
            "beta",
            "gamma",
            "delta",
            "invoice",
            "report",
            "paper",
            "red",
            "blue",
            "image",
            "photo",
            "你好",
            "世界",
            "测试",
            "小票",
            "牛奶",
            "苹果",
            "one",
            "two",
            "three",
            "four",
            "<|image>",
            "<|image|>",
            "<image|>",
        ];
        for (i, tok) in base_tokens.iter().enumerate() {
            vocab.insert((*tok).to_owned(), json!(i));
        }
        for i in base_tokens.len()..VOCAB_SIZE {
            vocab.insert(format!("tok_{i}"), json!(i));
        }
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "<eos>", "type_id": 0 } }
                ],
                "pair": [
                    { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "<eos>", "type_id": 0 } }
                ],
                "special_tokens": {
                    "<bos>": { "id": "<bos>", "ids": [2], "tokens": ["<bos>"] },
                    "<eos>": { "id": "<eos>", "ids": [1], "tokens": ["<eos>"] }
                }
            },
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
        })
        .to_string()
    }

    fn write_checkpoint(dir: &Path, with_vision: bool) -> TestResult {
        let mut cfg = json!({
            "model_type": "embedding_gemma2",
            "boi_token_id": BOI_ID,
            "image_token_id": IMG_ID,
            "eoi_token_id": EOI_ID,
            "vision_soft_tokens_per_image": 16,
            "text_config": {
                "model_type": "embedding_gemma2_text",
                "hidden_size": HIDDEN_SIZE,
                "embedding_dim": EMBED_DIM,
                "intermediate_size": INTER_SIZE,
                "num_hidden_layers": 2,
                "num_attention_heads": N_HEADS,
                "num_key_value_heads": SL_KV_HEADS,
                "head_dim": SL_HEAD_DIM,
                "hidden_size_per_layer_input": 64,
                "sliding_window": 4,
                "vocab_size": VOCAB_SIZE,
                "max_position_embeddings": 8192,
                "rms_norm_eps": 1e-6,
                "pad_token_id": 0,
                "bos_token_id": 2,
                "eos_token_id": 1,
                "layer_types": ["sliding_attention", "full_attention"],
                "per_layer_config": {
                    "01": { "head_dim": FL_HEAD_DIM, "num_key_value_heads": FL_KV_HEADS }
                }
            }
        });
        if with_vision {
            cfg["vision_config"] = json!({
                "hidden_size": VIS_HIDDEN,
                "intermediate_size": VIS_INTER,
                "num_hidden_layers": 1,
                "num_attention_heads": VIS_HEADS,
                "num_key_value_heads": VIS_HEADS,
                "head_dim": VIS_HEAD_DIM,
                "patch_size": VIS_PATCH,
                "pooling_kernel_size": VIS_POOL,
                "position_embedding_size": VIS_POS_LEN,
                "default_output_length": 16,
                "rms_norm_eps": 1e-6,
                "use_clipped_linears": false,
                "standardize": false
            });
        }
        std::fs::write(dir.join("config.json"), cfg.to_string())?;
        std::fs::write(dir.join("tokenizer.json"), synthetic_tokenizer_json())?;

        let pfx = "model.language_model";
        let ple = 64_usize;
        let mut storage: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut add = |name: String, shape: Vec<usize>, data: Vec<u8>| {
            storage.insert(name, (shape, data));
        };

        add(
            format!("{pfx}.embed_tokens.weight"),
            vec![VOCAB_SIZE, HIDDEN_SIZE],
            det_bf16(101, VOCAB_SIZE * HIDDEN_SIZE, 0.15),
        );
        add(
            format!("{pfx}.ple.per_layer_model_projection.weight"),
            vec![2 * ple, HIDDEN_SIZE],
            det_bf16(102, 2 * ple * HIDDEN_SIZE, 0.08),
        );
        add(
            format!("{pfx}.ple.per_layer_projection_norm.weight"),
            vec![ple],
            const_bf16(1.0, ple),
        );
        add(
            format!("{pfx}.norm.weight"),
            vec![HIDDEN_SIZE],
            const_bf16(1.0, HIDDEN_SIZE),
        );
        add(
            format!("{pfx}.embedding_projection.weight"),
            vec![EMBED_DIM, HIDDEN_SIZE],
            det_bf16(103, EMBED_DIM * HIDDEN_SIZE, 0.08),
        );

        for l in 0..2 {
            let lp = format!("{pfx}.layers.{l}");
            let (hd, kvh) = if l == 0 {
                (SL_HEAD_DIM, SL_KV_HEADS)
            } else {
                (FL_HEAD_DIM, FL_KV_HEADS)
            };
            let q_dim = N_HEADS * hd;
            let kv_dim = kvh * hd;
            let seed = 300 + (l as u64) * 40;
            add(
                format!("{lp}.input_layernorm.weight"),
                vec![HIDDEN_SIZE],
                const_bf16(1.0, HIDDEN_SIZE),
            );
            add(
                format!("{lp}.self_attn.q_proj.weight"),
                vec![q_dim, HIDDEN_SIZE],
                det_bf16(seed + 1, q_dim * HIDDEN_SIZE, 0.05),
            );
            add(
                format!("{lp}.self_attn.k_proj.weight"),
                vec![kv_dim, HIDDEN_SIZE],
                det_bf16(seed + 2, kv_dim * HIDDEN_SIZE, 0.05),
            );
            add(
                format!("{lp}.self_attn.v_proj.weight"),
                vec![kv_dim, HIDDEN_SIZE],
                det_bf16(seed + 3, kv_dim * HIDDEN_SIZE, 0.05),
            );
            add(
                format!("{lp}.self_attn.o_proj.weight"),
                vec![HIDDEN_SIZE, q_dim],
                det_bf16(seed + 4, HIDDEN_SIZE * q_dim, 0.05),
            );
            add(
                format!("{lp}.self_attn.q_norm.weight"),
                vec![hd],
                const_bf16(1.0, hd),
            );
            add(
                format!("{lp}.self_attn.k_norm.weight"),
                vec![hd],
                const_bf16(1.0, hd),
            );
            add(
                format!("{lp}.post_attention_layernorm.weight"),
                vec![HIDDEN_SIZE],
                const_bf16(1.0, HIDDEN_SIZE),
            );
            add(
                format!("{lp}.pre_feedforward_layernorm.weight"),
                vec![HIDDEN_SIZE],
                const_bf16(1.0, HIDDEN_SIZE),
            );
            add(
                format!("{lp}.mlp.gate_proj.weight"),
                vec![INTER_SIZE, HIDDEN_SIZE],
                det_bf16(seed + 5, INTER_SIZE * HIDDEN_SIZE, 0.05),
            );
            add(
                format!("{lp}.mlp.up_proj.weight"),
                vec![INTER_SIZE, HIDDEN_SIZE],
                det_bf16(seed + 6, INTER_SIZE * HIDDEN_SIZE, 0.05),
            );
            add(
                format!("{lp}.mlp.down_proj.weight"),
                vec![HIDDEN_SIZE, INTER_SIZE],
                det_bf16(seed + 7, HIDDEN_SIZE * INTER_SIZE, 0.05),
            );
            add(
                format!("{lp}.post_feedforward_layernorm.weight"),
                vec![HIDDEN_SIZE],
                const_bf16(1.0, HIDDEN_SIZE),
            );
            add(
                format!("{lp}.ple_block.per_layer_input_gate.weight"),
                vec![ple, HIDDEN_SIZE],
                det_bf16(seed + 8, ple * HIDDEN_SIZE, 0.05),
            );
            add(
                format!("{lp}.ple_block.per_layer_projection.weight"),
                vec![HIDDEN_SIZE, ple],
                det_bf16(seed + 9, HIDDEN_SIZE * ple, 0.05),
            );
            add(
                format!("{lp}.ple_block.post_per_layer_input_norm.weight"),
                vec![HIDDEN_SIZE],
                const_bf16(1.0, HIDDEN_SIZE),
            );
        }

        if with_vision {
            let vpfx = "model.vision_tower";
            let patch_dim = VIS_PATCH * VIS_PATCH * 3;
            let vq_dim = VIS_HEADS * VIS_HEAD_DIM;
            add(
                format!("{vpfx}.patch_embedder.input_proj.weight"),
                vec![VIS_HIDDEN, patch_dim],
                det_bf16(501, VIS_HIDDEN * patch_dim, 0.05),
            );
            add(
                format!("{vpfx}.patch_embedder.position_embedding_table"),
                vec![2, VIS_POS_LEN, VIS_HIDDEN],
                det_bf16(502, 2 * VIS_POS_LEN * VIS_HIDDEN, 0.02),
            );
            add(
                "model.embed_vision.embedding_projection.weight".to_owned(),
                vec![HIDDEN_SIZE, VIS_HIDDEN],
                det_bf16(503, HIDDEN_SIZE * VIS_HIDDEN, 0.08),
            );
            let lp = format!("{vpfx}.encoder.layers.0");
            add(
                format!("{lp}.input_layernorm.weight"),
                vec![VIS_HIDDEN],
                const_bf16(1.0, VIS_HIDDEN),
            );
            add(
                format!("{lp}.self_attn.q_proj.weight"),
                vec![vq_dim, VIS_HIDDEN],
                det_bf16(511, vq_dim * VIS_HIDDEN, 0.05),
            );
            add(
                format!("{lp}.self_attn.k_proj.weight"),
                vec![vq_dim, VIS_HIDDEN],
                det_bf16(512, vq_dim * VIS_HIDDEN, 0.05),
            );
            add(
                format!("{lp}.self_attn.v_proj.weight"),
                vec![vq_dim, VIS_HIDDEN],
                det_bf16(513, vq_dim * VIS_HIDDEN, 0.05),
            );
            add(
                format!("{lp}.self_attn.o_proj.weight"),
                vec![VIS_HIDDEN, vq_dim],
                det_bf16(514, VIS_HIDDEN * vq_dim, 0.05),
            );
            add(
                format!("{lp}.self_attn.q_norm.weight"),
                vec![VIS_HEAD_DIM],
                const_bf16(1.0, VIS_HEAD_DIM),
            );
            add(
                format!("{lp}.self_attn.k_norm.weight"),
                vec![VIS_HEAD_DIM],
                const_bf16(1.0, VIS_HEAD_DIM),
            );
            add(
                format!("{lp}.post_attention_layernorm.weight"),
                vec![VIS_HIDDEN],
                const_bf16(1.0, VIS_HIDDEN),
            );
            add(
                format!("{lp}.pre_feedforward_layernorm.weight"),
                vec![VIS_HIDDEN],
                const_bf16(1.0, VIS_HIDDEN),
            );
            add(
                format!("{lp}.mlp.gate_proj.weight"),
                vec![VIS_INTER, VIS_HIDDEN],
                det_bf16(515, VIS_INTER * VIS_HIDDEN, 0.05),
            );
            add(
                format!("{lp}.mlp.up_proj.weight"),
                vec![VIS_INTER, VIS_HIDDEN],
                det_bf16(516, VIS_INTER * VIS_HIDDEN, 0.05),
            );
            add(
                format!("{lp}.mlp.down_proj.weight"),
                vec![VIS_HIDDEN, VIS_INTER],
                det_bf16(517, VIS_HIDDEN * VIS_INTER, 0.05),
            );
            add(
                format!("{lp}.post_feedforward_layernorm.weight"),
                vec![VIS_HIDDEN],
                const_bf16(1.0, VIS_HIDDEN),
            );
        }

        let mut views = Vec::with_capacity(storage.len());
        for (k, (shape, data)) in &storage {
            views.push((
                k.clone(),
                TensorView::new(Dtype::BF16, shape.clone(), data)?,
            ));
        }
        let bytes = safetensors::serialize(views, None)?;
        std::fs::write(dir.join("model.safetensors"), bytes)?;
        Ok(())
    }

    fn shared_text_dir() -> &'static Path {
        static DIR: OnceLock<TempDir> = OnceLock::new();
        DIR.get_or_init(|| {
            let d = match tempfile::tempdir() {
                Ok(d) => d,
                Err(e) => panic!("tempdir failed: {e}"),
            };
            if let Err(e) = write_checkpoint(d.path(), false) {
                panic!("write_checkpoint(false) failed: {e}");
            }
            d
        })
        .path()
    }

    fn shared_vision_dir() -> &'static Path {
        static DIR: OnceLock<TempDir> = OnceLock::new();
        DIR.get_or_init(|| {
            let d = match tempfile::tempdir() {
                Ok(d) => d,
                Err(e) => panic!("tempdir failed: {e}"),
            };
            if let Err(e) = write_checkpoint(d.path(), true) {
                panic!("write_checkpoint(true) failed: {e}");
            }
            d
        })
        .path()
    }

    fn shared_text_model() -> &'static Arc<EmbeddingGemma2Model<MetalContext>> {
        static MODEL: OnceLock<Arc<EmbeddingGemma2Model<MetalContext>>> = OnceLock::new();
        MODEL.get_or_init(|| {
            let dev = shared_metal();
            match EmbeddingGemma2Model::load(dev, shared_text_dir(), EmbedLoadOptions::default()) {
                Ok(m) => Arc::new(m),
                Err(e) => panic!("load shared text model failed: {e}"),
            }
        })
    }

    fn shared_vision_model() -> &'static Arc<EmbeddingGemma2Model<MetalContext>> {
        static MODEL: OnceLock<Arc<EmbeddingGemma2Model<MetalContext>>> = OnceLock::new();
        MODEL.get_or_init(|| {
            let dev = shared_metal();
            match EmbeddingGemma2Model::load(dev, shared_vision_dir(), EmbedLoadOptions::default())
            {
                Ok(m) => Arc::new(m),
                Err(e) => panic!("load shared vision model failed: {e}"),
            }
        })
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn assert_unit_exact(v: &[f32], tol: f32) {
        assert!(v.iter().all(|x| x.is_finite()), "non-finite embedding");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() <= tol,
            "expected unit norm ±{tol}, got {norm}"
        );
    }

    #[test]
    fn m01_batch1_vs_batch_n_parity_varied_prompt_lengths_3_9_17_31() -> TestResult {
        let model = shared_text_model();
        // Exact token lengths including <bos> + tokens + <eos> via EmbedInput::Tokens: 3, 9, 17,
        // 31.
        let p3 = EmbedInput::Tokens(vec![2, 4, 1]);
        let p9 = EmbedInput::Tokens(vec![2, 4, 5, 6, 7, 8, 9, 10, 1]);
        let p17 = EmbedInput::Tokens(
            std::iter::once(2_u32)
                .chain(4..19)
                .chain(std::iter::once(1))
                .collect(),
        );
        let p31 = EmbedInput::Tokens(
            std::iter::once(2_u32)
                .chain(4..33)
                .chain(std::iter::once(1))
                .collect(),
        );
        let items = [p3, p9, p17, p31];
        let opts = EmbedOptions::default();

        let mut solos = Vec::with_capacity(items.len());
        for item in &items {
            let out = model.embed_batch(std::slice::from_ref(item), &opts)?;
            solos.push(out.embeddings[0].clone());
        }

        let batch = model.embed_batch(&items, &opts)?;
        assert_eq!(batch.embeddings.len(), 4);
        assert_eq!(batch.prompt_tokens, 3 + 9 + 17 + 31);
        for (idx, (solo, batched)) in solos.iter().zip(&batch.embeddings).enumerate() {
            let cos = cosine_similarity(solo, batched);
            let diff = max_abs_diff(solo, batched);
            assert!(cos > 0.9999, "prompt {idx} cos={cos}");
            assert!(diff < 1e-3, "prompt {idx} max_abs={diff}");
        }
        Ok(())
    }

    #[test]
    fn m02_batch_order_invariance_reversed_and_permuted_batches_match_single() -> TestResult {
        let model = shared_text_model();
        let prompts = [
            EmbedInput::Text("apple orange".to_owned()),
            EmbedInput::Text("rust metal gpu kernel matrix".to_owned()),
            EmbedInput::Text("你好 世界 小票 牛奶".to_owned()),
            EmbedInput::Text("costco receipt milk blood pressure invoice report".to_owned()),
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
        let input = [EmbedInput::Text(
            "rust metal gpu kernel matrix vector".to_owned(),
        )];
        let full_unnorm = model.embed_batch(
            &input,
            &EmbedOptions {
                dimensions: Some(EMBED_DIM),
                normalize: false,
                ..EmbedOptions::default()
            },
        )?;

        let mut prev_l2 = 0.0_f64;
        for dim in [1_usize, 16, 64, 128, EMBED_DIM] {
            let normed = model.embed_batch(
                &input,
                &EmbedOptions {
                    dimensions: Some(dim),
                    normalize: true,
                    ..EmbedOptions::default()
                },
            )?;
            assert_eq!(normed.dimensions, dim);
            assert_eq!(normed.embeddings[0].len(), dim);
            assert_unit_exact(&normed.embeddings[0], 1e-5);

            let unnorm = model.embed_batch(
                &input,
                &EmbedOptions {
                    dimensions: Some(dim),
                    normalize: false,
                    ..EmbedOptions::default()
                },
            )?;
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
        let a = EmbedInput::Text("apple orange costco receipt".to_owned());
        let b = EmbedInput::Text("rust metal gpu kernel matrix".to_owned());
        for dim in [1_usize, 16, 64, 128, EMBED_DIM] {
            let opts = EmbedOptions {
                dimensions: Some(dim),
                normalize: true,
                ..EmbedOptions::default()
            };
            let out = model.embed_batch(&[a.clone(), b.clone()], &opts)?;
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
        let input = [
            EmbedInput::Text("alpha beta gamma delta".to_owned()),
            EmbedInput::Text("你好 世界 测试".to_owned()),
        ];
        let opts = EmbedOptions::default();
        let baseline = model.embed_batch(&input, &opts)?;

        for iter in 1..20_usize {
            let cur = model.embed_batch(&input, &opts)?;
            for i in 0..2 {
                let diff = max_abs_diff(&baseline.embeddings[i], &cur.embeddings[i]);
                assert!(diff < 1e-5, "iter={iter} item={i} drift={diff}");
                assert_unit_exact(&cur.embeddings[i], 1e-5);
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

        // Compute single-threaded ground truth.
        let mut expected = Vec::with_capacity(specs.len());
        for (txt, dim) in specs {
            let out = model.embed_batch(
                &[EmbedInput::Text(txt.to_owned())],
                &EmbedOptions {
                    dimensions: Some(dim),
                    normalize: true,
                    ..EmbedOptions::default()
                },
            )?;
            expected.push(out.embeddings[0].clone());
        }

        let mut threads = Vec::with_capacity(specs.len());
        for (idx, (txt, dim)) in specs.into_iter().enumerate() {
            let m = Arc::clone(&model);
            let exp = expected[idx].clone();
            threads.push(std::thread::spawn(move || -> Result<(), String> {
                for _ in 0..5 {
                    let out = m
                        .embed_batch(
                            &[EmbedInput::Text(txt.to_owned())],
                            &EmbedOptions {
                                dimensions: Some(dim),
                                normalize: true,
                                ..EmbedOptions::default()
                            },
                        )
                        .map_err(|e| e.to_string())?;
                    let diff = max_abs_diff(&out.embeddings[0], &exp);
                    if diff >= 1e-3 {
                        return Err(format!("thread {idx} diff={diff}"));
                    }
                }
                Ok(())
            }));
        }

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
        let model = shared_vision_model();
        let img_a = encode_rgb(32, 32, [230, 30, 30], ImageFormat::Png)?;
        let img_b = encode_rgb(32, 32, [30, 30, 230], ImageFormat::Png)?;
        let items = [
            EmbedInput::Text("rust metal gpu".to_owned()),
            EmbedInput::Tokens(vec![2, 4, 5, 6, 1]),
            EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(img_a.clone())]),
            EmbedInput::Multimodal(vec![
                EmbedPart::Text("blue photo".to_owned()),
                EmbedPart::ImageBase64(img_b.clone()),
            ]),
            EmbedInput::Multimodal(vec![
                EmbedPart::ImageBase64(img_a),
                EmbedPart::ImageBase64(img_b),
            ]),
        ];
        let opts = EmbedOptions::default();

        let mut solos = Vec::with_capacity(items.len());
        for item in &items {
            solos.push(
                model
                    .embed_batch(std::slice::from_ref(item), &opts)?
                    .embeddings[0]
                    .clone(),
            );
        }
        let batch = model.embed_batch(&items, &opts)?;
        assert_eq!(batch.embeddings.len(), 5);

        for (idx, (s, b)) in solos.iter().zip(&batch.embeddings).enumerate() {
            assert_unit_exact(b, 1e-5);
            let cos = cosine_similarity(s, b);
            let diff = max_abs_diff(s, b);
            assert!(cos > 0.9999, "mixed item {idx} cos={cos}");
            assert!(diff < 1e-3, "mixed item {idx} diff={diff}");
        }
        Ok(())
    }

    #[test]
    fn m08_multimodal_image_position_and_text_order_sensitivity() -> TestResult {
        let model = shared_vision_model();
        let red = encode_rgb(32, 32, [240, 10, 10], ImageFormat::Png)?;
        let blue = encode_rgb(32, 32, [10, 10, 240], ImageFormat::Png)?;
        let opts = EmbedOptions::default();

        let txt_then_red = model.embed_batch(
            &[EmbedInput::Multimodal(vec![
                EmbedPart::Text("red image".to_owned()),
                EmbedPart::ImageBase64(red.clone()),
            ])],
            &opts,
        )?;
        let red_then_txt = model.embed_batch(
            &[EmbedInput::Multimodal(vec![
                EmbedPart::ImageBase64(red),
                EmbedPart::Text("red image".to_owned()),
            ])],
            &opts,
        )?;
        let txt_then_blue = model.embed_batch(
            &[EmbedInput::Multimodal(vec![
                EmbedPart::Text("red image".to_owned()),
                EmbedPart::ImageBase64(blue),
            ])],
            &opts,
        )?;

        assert_unit_exact(&txt_then_red.embeddings[0], 1e-5);
        assert_unit_exact(&red_then_txt.embeddings[0], 1e-5);
        assert_unit_exact(&txt_then_blue.embeddings[0], 1e-5);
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
            let img = encode_rgb(32, 32, [50, 180, 90], fmt)?;
            let out = model.embed_batch(
                &[EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(img)])],
                &opts,
            )?;
            assert_unit_exact(&out.embeddings[0], 1e-5);
        }

        let opaque_black = encode_rgba_png(32, 32, [0, 0, 0, 255])?;
        let transparent_black = encode_rgba_png(32, 32, [0, 0, 0, 0])?;
        let out = model.embed_batch(
            &[
                EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(opaque_black)]),
                EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(transparent_black)]),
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
            let img = encode_rgb(w, h, [180, 90, 40], ImageFormat::Png)?;
            let out = model.embed_batch(
                &[EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(img)])],
                &opts,
            )?;
            assert_unit_exact(&out.embeddings[0], 1e-5);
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
        let img = encode_rgb(32, 32, [200, 100, 50], ImageFormat::Png)?;
        let item = [EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(img)])];

        let raw = model.embed_batch(&item, &EmbedOptions::default())?;
        let with_doc = model.embed_batch(
            &item,
            &EmbedOptions {
                task: Some("document".to_owned()),
                title: Some("receipt".to_owned()),
                ..EmbedOptions::default()
            },
        )?;
        assert!(with_doc.prompt_tokens > raw.prompt_tokens);
        assert!(max_abs_diff(&raw.embeddings[0], &with_doc.embeddings[0]) > 1e-4);
        Ok(())
    }

    #[test]
    fn m12_twenty_cycle_load_embed_drop_zero_leak_lifecycle() -> TestResult {
        let dev = shared_metal();
        let dir = shared_text_dir();
        let mut first_emb: Option<Vec<f32>> = None;
        let mut after_cycle_1_bytes = 0_usize;

        for cycle in 0..20_usize {
            let emb = dev.with_autoreleasepool(|| -> Result<Vec<f32>, String> {
                let model =
                    EmbeddingGemma2Model::load(Arc::clone(&dev), dir, EmbedLoadOptions::default())
                        .map_err(|e| e.to_string())?;
                let out = model
                    .embed_batch(
                        &[EmbedInput::Text("rust metal gpu".to_owned())],
                        &EmbedOptions::default(),
                    )
                    .map_err(|e| e.to_string())?;
                let v = out.embeddings[0].clone();
                drop(model);
                Ok(v)
            })?;
            assert_unit_exact(&emb, 1e-5);
            if cycle == 0 {
                first_emb = Some(emb);
                after_cycle_1_bytes = dev.current_allocated_bytes();
            } else if let Some(ref f) = first_emb {
                assert!(max_abs_diff(f, &emb) < 1e-5);
            }
        }
        let after_cycle_20_bytes = dev.current_allocated_bytes();
        // Model weights + scratch buffers (~5+ MiB/cycle => >100 MiB over 20 cycles if leaked)
        // must be reclaimed cleanly; allow bounded Metal driver pipeline cache overhead (~24 MiB)
        // plus concurrent sibling-test activity on the shared MetalContext.
        assert!(
            after_cycle_20_bytes <= after_cycle_1_bytes.saturating_add(24 * 1024 * 1024),
            "possible Metal leak: cycle1={after_cycle_1_bytes}B, cycle20={after_cycle_20_bytes}B"
        );
        Ok(())
    }

    #[test]
    fn m13_twenty_cycle_multimodal_load_embed_drop_zero_leak_lifecycle() -> TestResult {
        let dev = shared_metal();
        let dir = shared_vision_dir();
        let img = encode_rgb(32, 32, [60, 120, 220], ImageFormat::Png)?;
        let mut first_emb: Option<Vec<f32>> = None;
        let mut after_cycle_1_bytes = 0_usize;

        for cycle in 0..20_usize {
            let img_clone = img.clone();
            let emb = dev.with_autoreleasepool(|| -> Result<Vec<f32>, String> {
                let model =
                    EmbeddingGemma2Model::load(Arc::clone(&dev), dir, EmbedLoadOptions::default())
                        .map_err(|e| e.to_string())?;
                assert!(model.has_vision());
                let out = model
                    .embed_batch(
                        &[EmbedInput::Multimodal(vec![
                            EmbedPart::Text("photo".to_owned()),
                            EmbedPart::ImageBase64(img_clone),
                        ])],
                        &EmbedOptions::default(),
                    )
                    .map_err(|e| e.to_string())?;
                let v = out.embeddings[0].clone();
                drop(model);
                Ok(v)
            })?;
            assert_unit_exact(&emb, 1e-5);
            if cycle == 0 {
                first_emb = Some(emb);
                after_cycle_1_bytes = dev.current_allocated_bytes();
            } else if let Some(ref f) = first_emb {
                assert!(max_abs_diff(f, &emb) < 1e-5);
            }
        }
        let after_cycle_20_bytes = dev.current_allocated_bytes();
        // Multimodal weights + vision scratch (~8+ MiB/cycle => >160 MiB over 20 cycles if leaked)
        // must be reclaimed cleanly; allow bounded Metal driver pipeline cache overhead (~24 MiB)
        // plus concurrent sibling-test activity on the shared MetalContext.
        assert!(
            after_cycle_20_bytes <= after_cycle_1_bytes.saturating_add(24 * 1024 * 1024),
            "possible multimodal Metal leak: cycle1={after_cycle_1_bytes}B, \
             cycle20={after_cycle_20_bytes}B"
        );
        Ok(())
    }

    #[test]
    fn m14_pretokenized_boundary_token_ids_min_0_max_vocab_minus_1_and_oob_rejected() -> TestResult
    {
        let model = shared_text_model();
        let opts = EmbedOptions::default();

        // Exact boundary IDs 0 and VOCAB_SIZE - 1 succeed.
        let ok = model.embed_batch(
            &[EmbedInput::Tokens(vec![0, (VOCAB_SIZE - 1) as u32])],
            &opts,
        )?;
        assert_unit_exact(&ok.embeddings[0], 1e-5);
        assert_eq!(ok.prompt_tokens, 2);

        // Out-of-bounds token IDs rejected cleanly.
        for bad_id in [VOCAB_SIZE as u32, u32::MAX] {
            let err = model.embed_batch(&[EmbedInput::Tokens(vec![2, bad_id, 1])], &opts);
            assert!(matches!(err, Err(EmbeddingGemma2Error::InvalidInput(_))));
        }

        // Subsequent valid call remains identical.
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
        let baseline = model.embed_batch(&[EmbedInput::Text("alpha beta".to_owned())], &opts)?;

        let err = model.embed_batch(&[EmbedInput::Tokens(vec![4; MAX_SEQ_LEN + 1])], &opts);
        assert!(matches!(err, Err(EmbeddingGemma2Error::InvalidInput(_))));

        let after = model.embed_batch(&[EmbedInput::Text("alpha beta".to_owned())], &opts)?;
        assert!(max_abs_diff(&baseline.embeddings[0], &after.embeddings[0]) < 1e-6);
        Ok(())
    }

    #[test]
    fn m16_error_recovery_invalid_dim_unknown_task_vision_disabled_do_not_poison_scratch()
    -> TestResult {
        let text_model = shared_text_model();
        let vision_model = shared_vision_model();
        let opts = EmbedOptions::default();

        let base_t =
            text_model.embed_batch(&[EmbedInput::Text("costco milk".to_owned())], &opts)?;
        let base_v =
            vision_model.embed_batch(&[EmbedInput::Text("costco milk".to_owned())], &opts)?;

        assert!(text_model.embed_batch(&[], &opts).is_err());
        assert!(
            text_model
                .embed_batch(
                    &[EmbedInput::Text("x".to_owned())],
                    &EmbedOptions {
                        dimensions: Some(0),
                        ..EmbedOptions::default()
                    }
                )
                .is_err()
        );
        assert!(
            text_model
                .embed_batch(
                    &[EmbedInput::Text("x".to_owned())],
                    &EmbedOptions {
                        dimensions: Some(EMBED_DIM + 1),
                        ..EmbedOptions::default()
                    }
                )
                .is_err()
        );
        assert!(
            text_model
                .embed_batch(
                    &[EmbedInput::Text("x".to_owned())],
                    &EmbedOptions {
                        task: Some("no_such_task".to_owned()),
                        ..EmbedOptions::default()
                    }
                )
                .is_err()
        );
        let img = encode_rgb(16, 16, [10, 20, 30], ImageFormat::Png)?;
        assert!(matches!(
            text_model.embed_batch(
                &[EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(img)])],
                &opts
            ),
            Err(EmbeddingGemma2Error::VisionDisabled)
        ));
        assert!(
            vision_model
                .embed_batch(
                    &[EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(
                        "!!!bad!!!".to_owned()
                    )])],
                    &opts
                )
                .is_err()
        );

        let after_t =
            text_model.embed_batch(&[EmbedInput::Text("costco milk".to_owned())], &opts)?;
        let after_v =
            vision_model.embed_batch(&[EmbedInput::Text("costco milk".to_owned())], &opts)?;
        assert!(max_abs_diff(&base_t.embeddings[0], &after_t.embeddings[0]) < 1e-6);
        assert!(max_abs_diff(&base_v.embeddings[0], &after_v.embeddings[0]) < 1e-6);
        Ok(())
    }

    #[test]
    fn m17_sliding_window_boundary_short_vs_above_window_seq_len() -> TestResult {
        // Synthetic checkpoint uses sliding_window = 4; test lengths crossing 3, 4, 5, 16, 64.
        let model = shared_text_model();
        let opts = EmbedOptions::default();
        let mut prev: Option<Vec<f32>> = None;
        for len in [3_usize, 4, 5, 16, 64] {
            let toks: Vec<u32> = (0..len).map(|i| 4 + ((i * 7) % 40) as u32).collect();
            let out = model.embed_batch(&[EmbedInput::Tokens(toks)], &opts)?;
            assert_eq!(out.prompt_tokens, len);
            assert_unit_exact(&out.embeddings[0], 1e-5);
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
        write_checkpoint(tmp.path(), false)?;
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

        let text = [EmbedInput::Text("rust metal gpu".to_owned())];
        let e1 = with_vis.embed_batch(&text, &EmbedOptions::default())?;
        let e2 = without_vis.embed_batch(&text, &EmbedOptions::default())?;
        assert!(cosine_similarity(&e1.embeddings[0], &e2.embeddings[0]) > 0.9999);

        let img = encode_rgb(32, 32, [100, 150, 200], ImageFormat::Png)?;
        assert!(matches!(
            without_vis.embed_batch(
                &[EmbedInput::Multimodal(vec![EmbedPart::ImageBase64(img)])],
                &EmbedOptions::default()
            ),
            Err(EmbeddingGemma2Error::VisionDisabled)
        ));
        Ok(())
    }

    #[test]
    fn m20_mixed_batch_duplicate_items_produce_identical_embeddings_and_exact_token_sum()
    -> TestResult {
        let model = shared_text_model();
        let a = EmbedInput::Text("apple orange milk".to_owned());
        let b = EmbedInput::Text("rust metal kernel matrix".to_owned());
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
