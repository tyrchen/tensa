//! Strictly orthogonal hardware-poison, canary OOB sentinel, non-zero offset slice, and
//! 100-step ring KV wrap/truncate/reset E2E suite for `gemma4-backbone` (`clade:VP-50` Domain D40).
//!
//! Zero overlap with `gemma4_backbone_e2e.rs`:
//! - Cross-platform CPU tests (15): extreme RoPE positions (`0..131072`) & angle-addition
//!   identities, extreme `rope_theta` (`10..1e12`) & partial rotary stability, adversarial JSON
//!   configs, asymmetric KV-sharing schedules, `1x1` & `1:100` multi-format image decode
//!   (PNG/JPEG/WebP/GIF), truncated-header fuzzing, corrupt IHDR/CRC/zero-dim rejection, exact DoS
//!   boundaries (`MAX_IMAGE_SIDE`, `MAX_IMAGE_PIXELS`, `MAX_IMAGE_BYTES`), malformed data URIs,
//!   safetensors inverted/OOB/unaligned/unsupported-dtype header poisoning, prime-dim
//!   `resized_size` invariants.
//! - Apple Metal E2E tests (35, isolated in `#[cfg(all(target_os = "macos", not(feature =
//!   "cuda")))] mod metal_e2e`):
//!   - Causal future & out-of-window NaN poisoning on `causal_ring_sdpa` (single-pass & 2-pass
//!     Split-KV, full attention & wrapped sliding window, intra-chunk causal isolation).
//!   - `0xDEADBEEF` pre/post canary OOB sentinels + NaN-guarded non-zero offset slices across
//!     `rmsnorm`, `rmsnorm_clamped`, `residual_add_rmsnorm*`, `geglu_mul/split`,
//!     `qkv_norm_rope_split`, `q_norm_rope`, `qkv_norm_rope_write_kv`, `linear_bf16`
//!     (`M=1,3,7,17,33,65`, `N=1,5,19,37,65,129`, `K=64,128,192`), `linear_weight_fwd`
//!     (`Q4/Q5/Q6/Q8/Mixed`), `embed_gather_scaled`/`embed_weight_scaled`, `ple_combine`/
//!     `ple_proj_only`, `lm_head_argmax`, `sample_histogram`, Vision Tower kernels, backward
//!     kernels, `try_qmv_geglu*`, `prefix_bidir_sdpa`/`bidir_window_sdpa`/`shared_prefix_sdpa`,
//!     chained single-arena canary-moat microblock, 50-cycle reuse determinism, and multi-thread
//!     isolation.
//!   - 100-step ring KV 3x wrap + NaN poison + truncate + overwrite + reset lifecycle (both
//!     low-level kernel and full synthetic `Gemma4Backbone`).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::io::Cursor;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use half::bf16;
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::json;
use tempfile::tempdir;
use tensa_core::SafetensorsRepo;
use tensa_gemma4_backbone::{
    Gemma4ModelConfig, LayerAttentionType, MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE,
    RopeParams, decode_and_prepare_image, load_bf16_vec, resized_size, soft_tokens,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

// ---------------------------------------------------------------------------
// Cross-platform helpers
// ---------------------------------------------------------------------------

fn encode_rgb_b64(img: &RgbImage, fmt: ImageFormat) -> Result<String, Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), fmt)?;
    Ok(BASE64_STANDARD.encode(&buf))
}

fn encode_rgb_bytes(
    img: &RgbImage,
    fmt: ImageFormat,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), fmt)?;
    Ok(buf)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn craft_png_ihdr(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    corrupt_crc: bool,
) -> Vec<u8> {
    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, 0]);
    let mut c = crc32(&ihdr);
    if corrupt_crc {
        c ^= 0xdead_beef;
    }
    out.extend_from_slice(&13_u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&c.to_be_bytes());
    let iend = b"IEND";
    out.extend_from_slice(&0_u32.to_be_bytes());
    out.extend_from_slice(iend);
    out.extend_from_slice(&crc32(iend).to_be_bytes());
    out
}

fn minimal_text_cfg_json() -> serde_json::Value {
    json!({
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "global_head_dim": 128,
        "sliding_window": 16,
        "vocab_size": 256,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention"
        ]
    })
}

fn write_raw_safetensors(
    path: &std::path::Path,
    header_json: &serde_json::Value,
    payload: &[u8],
) -> TestResult {
    let header_bytes = serde_json::to_vec(header_json)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(payload);
    std::fs::write(path, out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Cross-platform CPU tests (1-15)
// ---------------------------------------------------------------------------

#[test]
fn test_rope_extreme_positions_numerical_stability_unit_norm() -> TestResult {
    let mut cfg = Gemma4ModelConfig::from_json_str(
        &json!({ "text_config": minimal_text_cfg_json() }).to_string(),
    )?;
    let head_dim = 32_usize;
    let half = head_dim / 2;
    let max_pos = 131_073_usize;
    cfg.text.head_dim = head_dim;
    cfg.text.rope_parameters.sliding_attention = RopeParams {
        rope_theta: 1_000_000.0,
        rope_type: "default".into(),
        partial_rotary_factor: 1.0,
    };
    let (cos_tbl, sin_tbl) = cfg
        .text
        .build_rope_tables(LayerAttentionType::SlidingAttention, max_pos);
    assert_eq!(cos_tbl.len(), max_pos * half);
    assert_eq!(sin_tbl.len(), max_pos * half);

    for pos in [0_usize, 1, 8_192, 65_536, 131_072] {
        let base = pos * half;
        for d in 0..half {
            let c = cos_tbl[base + d];
            let s = sin_tbl[base + d];
            assert!(
                c.is_finite() && s.is_finite(),
                "non-finite at pos={pos} d={d}"
            );
            let norm_sq = c * c + s * s;
            assert!(
                (norm_sq - 1.0).abs() < 1e-5,
                "unit-circle drift at pos={pos} d={d}: cos^2+sin^2={norm_sq}"
            );
            if pos == 0 {
                assert!((c - 1.0).abs() < 1e-7);
                assert!(s.abs() < 1e-7);
            }
        }
    }
    // Verify high-frequency lane actually rotated away from pos=0 at pos=65536 & 131072
    assert!((cos_tbl[65_536 * half] - 1.0).abs() > 1e-2 || sin_tbl[65_536 * half].abs() > 1e-2);
    assert!((cos_tbl[131_072 * half] - 1.0).abs() > 1e-2 || sin_tbl[131_072 * half].abs() > 1e-2);
    Ok(())
}

#[test]
fn test_rope_extreme_theta_and_tiny_partial_rotary_stability() -> TestResult {
    let mut cfg = Gemma4ModelConfig::from_json_str(
        &json!({ "text_config": minimal_text_cfg_json() }).to_string(),
    )?;
    let head_dim = 64_usize;
    let half = head_dim / 2;
    cfg.text.head_dim = head_dim;

    for &theta in &[10.0_f64, 10_000.0, 1e6, 1e8, 1e10, 1e12] {
        for &(rope_type, prf) in &[
            ("default", 1.0_f64),
            ("default", 0.25),
            ("proportional", 0.0625),
            ("proportional", 0.5),
            ("proportional", 1.0),
        ] {
            cfg.text.rope_parameters.sliding_attention = RopeParams {
                rope_theta: theta,
                rope_type: rope_type.into(),
                partial_rotary_factor: prf,
            };
            let (cos_tbl, sin_tbl) = cfg
                .text
                .build_rope_tables(LayerAttentionType::SlidingAttention, 128);
            for (idx, (&c, &s)) in cos_tbl.iter().zip(sin_tbl.iter()).enumerate() {
                assert!(
                    c.is_finite() && s.is_finite(),
                    "non-finite theta={theta} type={rope_type} prf={prf} idx={idx}"
                );
                assert!(
                    (c * c + s * s - 1.0).abs() < 1e-5,
                    "norm error theta={theta} idx={idx}"
                );
            }
            if rope_type == "proportional" && prf < 1.0 {
                let rot_half = ((head_dim as f64 * prf) as usize) / 2;
                let row = 127 * half;
                for d in rot_half..half {
                    assert_eq!(cos_tbl[row + d], 1.0, "unrotated cos must be 1.0");
                    assert_eq!(sin_tbl[row + d], 0.0, "unrotated sin must be 0.0");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_rope_angle_addition_identity_at_large_positions() -> TestResult {
    let mut cfg = Gemma4ModelConfig::from_json_str(
        &json!({ "text_config": minimal_text_cfg_json() }).to_string(),
    )?;
    let head_dim = 32_usize;
    let half = head_dim / 2;
    cfg.text.head_dim = head_dim;
    cfg.text.rope_parameters.sliding_attention = RopeParams {
        rope_theta: 1_000_000.0,
        rope_type: "default".into(),
        partial_rotary_factor: 1.0,
    };
    let (cos_tbl, sin_tbl) = cfg
        .text
        .build_rope_tables(LayerAttentionType::SlidingAttention, 131_073);

    for &(a, b) in &[(1_usize, 8_192_usize), (8_192, 65_536), (65_536, 65_536)] {
        let ab = a + b;
        for d in 0..half {
            let ca = f64::from(cos_tbl[a * half + d]);
            let sa = f64::from(sin_tbl[a * half + d]);
            let cb = f64::from(cos_tbl[b * half + d]);
            let sb = f64::from(sin_tbl[b * half + d]);
            let want_c = ca * cb - sa * sb;
            let want_s = sa * cb + ca * sb;
            let got_c = f64::from(cos_tbl[ab * half + d]);
            let got_s = f64::from(sin_tbl[ab * half + d]);
            assert!(
                (got_c - want_c).abs() < 2e-3 && (got_s - want_s).abs() < 2e-3,
                "angle-addition drift at a={a} b={b} d={d}: got=({got_c},{got_s}) \
                 want=({want_c},{want_s})"
            );
        }
    }
    Ok(())
}

#[test]
fn test_config_adversarial_json_edge_cases_and_extreme_values() {
    let bad_payloads = [
        "{}",
        "not json at all",
        r#"{"text_config": {"hidden_size": 0, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 16, "layer_types": ["full_attention"]}}"#,
        r#"{"text_config": {"hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 0, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 16, "layer_types": ["full_attention"]}}"#,
        r#"{"text_config": {"hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 3, "head_dim": 64, "vocab_size": 16, "layer_types": ["full_attention"]}}"#,
        r#"{"text_config": {"hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 16, "layer_types": ["full_attention"]}}"#,
        r#"{"text_config": {"hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 0, "vocab_size": 16, "layer_types": ["full_attention", "full_attention"]}}"#,
        r#"{"text_config": {"hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 0, "layer_types": ["full_attention", "full_attention"]}}"#,
        r#"{"text_config": {"hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 16, "num_kv_shared_layers": 3, "layer_types": ["full_attention", "full_attention"]}}"#,
    ];
    for (idx, payload) in bad_payloads.iter().enumerate() {
        let parsed = Gemma4ModelConfig::from_json_str(payload).and_then(|c| {
            c.validate()?;
            Ok(c)
        });
        assert!(
            parsed.is_err(),
            "adversarial config case {idx} should have been rejected"
        );
    }
}

#[test]
fn test_config_kv_sharing_extreme_asymmetric_layer_schedules() -> TestResult {
    let cfg_json = json!({
        "text_config": {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 5,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 128,
            "global_head_dim": 256,
            "sliding_window": 32,
            "vocab_size": 256,
            "num_kv_shared_layers": 3,
            "use_double_wide_mlp": true,
            "attention_k_eq_v": true,
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention"
            ]
        }
    });
    let cfg = Gemma4ModelConfig::from_json_str(&cfg_json.to_string())?;
    cfg.validate()?;
    assert_eq!(cfg.text.first_kv_shared_layer(), 2);
    assert_eq!(
        cfg.text
            .kv_source_layer_for(LayerAttentionType::SlidingAttention),
        Some(0)
    );
    assert_eq!(
        cfg.text
            .kv_source_layer_for(LayerAttentionType::FullAttention),
        Some(1)
    );
    assert!(cfg.text.stores_shared_kv(0));
    assert!(cfg.text.stores_shared_kv(1));
    assert!(!cfg.text.stores_shared_kv(2));
    // Layer 0 (sliding): head_dim=128, kvh=2, k_eq_v=false
    assert_eq!(cfg.text.layer_attn_dims(0), (128, 2, false));
    // Layer 1 (full): global_head_dim=256, global_kvh=1, k_eq_v=true
    assert_eq!(cfg.text.layer_attn_dims(1), (256, 1, true));
    // Double-wide MLP on shared layers (2,3,4)
    assert_eq!(cfg.text.layer_intermediate_size(0), 256);
    assert_eq!(cfg.text.layer_intermediate_size(2), 512);
    assert_eq!(cfg.text.layer_intermediate_size(4), 512);
    Ok(())
}

#[test]
fn test_vision_decode_1x1_png_jpeg_webp_gif_roundtrip() -> TestResult {
    let (patch_size, pool, max_soft) = (16_usize, 3_usize, 64_usize);
    let (want_w, want_h) = resized_size(1, 1, patch_size, pool, max_soft);
    let want_soft = soft_tokens(1, 1, patch_size, pool, max_soft);
    let img = RgbImage::from_pixel(1, 1, Rgb([173, 42, 211]));
    for fmt in [
        ImageFormat::Png,
        ImageFormat::Jpeg,
        ImageFormat::WebP,
        ImageFormat::Gif,
    ] {
        let b64 = encode_rgb_b64(&img, fmt)?;
        let prep = decode_and_prepare_image(&b64, patch_size, pool, max_soft)?;
        assert_eq!(prep.patch_w * patch_size, want_w);
        assert_eq!(prep.patch_h * patch_size, want_h);
        assert_eq!(prep.num_soft_tokens, want_soft);
        assert_eq!(
            prep.patches_bf16.len(),
            prep.patch_w * prep.patch_h * patch_size * patch_size * 3
        );
        for &v in &prep.patches_bf16 {
            let f = v.to_f32();
            assert!(
                f.is_finite() && (-1.05..=1.05).contains(&f),
                "out-of-range pixel {f} for {fmt:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_vision_decode_extreme_1_to_100_horizontal_and_vertical_aspect() -> TestResult {
    let (patch_size, pool) = (16_usize, 3_usize);
    for &(w, h) in &[(1_u32, 100_u32), (100, 1), (2, 200), (200, 2)] {
        let mut img = RgbImage::new(w, h);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([((x * 13) % 255) as u8, ((y * 17) % 255) as u8, 128]);
        }
        let b64 = encode_rgb_b64(&img, ImageFormat::Png)?;
        let prep = decode_and_prepare_image(&b64, patch_size, pool, 70)?;
        let (want_w, want_h) = resized_size(w as usize, h as usize, patch_size, pool, 70);
        assert_eq!(prep.patch_w * patch_size, want_w);
        assert_eq!(prep.patch_h * patch_size, want_h);
        assert!(prep.num_soft_tokens >= 1 && prep.num_soft_tokens <= 70);
        assert!(prep.patches_bf16.iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn test_vision_decode_truncated_headers_all_four_formats() -> TestResult {
    let (patch_size, pool) = (16_usize, 3_usize);
    let img = RgbImage::from_pixel(16, 16, Rgb([10, 200, 50]));
    for fmt in [
        ImageFormat::Png,
        ImageFormat::Jpeg,
        ImageFormat::WebP,
        ImageFormat::Gif,
    ] {
        let raw = encode_rgb_bytes(&img, fmt)?;
        for &cut in &[0_usize, 1, 4, 8, 16, raw.len() / 2] {
            if cut < raw.len() {
                let b64 = BASE64_STANDARD.encode(&raw[..cut]);
                assert!(
                    decode_and_prepare_image(&b64, patch_size, pool, 64).is_err(),
                    "truncated {fmt:?} ({cut}/{} bytes) must fail",
                    raw.len()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_vision_decode_corrupt_ihdr_crc_and_zero_dimensions() {
    let cases = [
        ("zero_0x0", craft_png_ihdr(0, 0, 8, 2, false)),
        ("zero_0x64", craft_png_ihdr(0, 64, 8, 2, false)),
        ("zero_64x0", craft_png_ihdr(64, 0, 8, 2, false)),
        ("corrupt_crc", craft_png_ihdr(16, 16, 8, 2, true)),
        ("invalid_bit_depth", craft_png_ihdr(16, 16, 3, 2, false)),
        ("invalid_color_type", craft_png_ihdr(16, 16, 8, 9, false)),
    ];
    for (label, raw) in cases {
        let b64 = BASE64_STANDARD.encode(&raw);
        assert!(
            decode_and_prepare_image(&b64, 16, 3, 64).is_err(),
            "corrupt PNG case '{label}' must fail"
        );
    }
}

#[test]
fn test_vision_decode_huge_dimension_dos_boundaries() {
    let dos_cases = [
        (
            "side_w_over",
            craft_png_ihdr(MAX_IMAGE_SIDE + 1, 1, 8, 2, false),
        ),
        (
            "side_h_over",
            craft_png_ihdr(1, MAX_IMAGE_SIDE + 1, 8, 2, false),
        ),
        (
            "pixels_over_square",
            craft_png_ihdr(4097, 4096, 8, 2, false),
        ),
        ("pixels_over_rect", craft_png_ihdr(8192, 2049, 8, 2, false)),
        (
            "u32_max_dim",
            craft_png_ihdr(0x7fff_ffff, 0x7fff_ffff, 8, 2, false),
        ),
    ];
    const { assert!(4097_u64 * 4096_u64 > MAX_IMAGE_PIXELS) };
    for (label, raw) in dos_cases {
        let b64 = BASE64_STANDARD.encode(&raw);
        assert!(
            decode_and_prepare_image(&b64, 16, 3, 64).is_err(),
            "DoS PNG '{label}' must be rejected before decode"
        );
    }
    // Payload exceeding MAX_IMAGE_BYTES must also be rejected cleanly.
    let huge_raw = vec![0_u8; MAX_IMAGE_BYTES + 16];
    let huge_b64 = BASE64_STANDARD.encode(&huge_raw);
    assert!(decode_and_prepare_image(&huge_b64, 16, 3, 64).is_err());
}

#[test]
fn test_vision_decode_malformed_data_uri_and_whitespace_poison() {
    let bad_inputs = [
        "",
        "   ",
        "data:image/;base64,AAAA",
        "data:image/png;base64",
        "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
        "data:image/png!evil;base64,AAAA",
        "data:text/plain;base64,SGVsbG8=",
        "data:image/png;base64,AA\0AA",
        "not_base64_with_unicode_\u{202E}!!!",
    ];
    for s in bad_inputs {
        assert!(
            decode_and_prepare_image(s, 16, 3, 64).is_err(),
            "malformed input '{s}' should error"
        );
    }
}

#[test]
fn test_safetensors_header_poison_inverted_and_oob_offsets() -> TestResult {
    // 1) Inverted offsets [16, 8]
    {
        let dir = tempdir()?;
        write_raw_safetensors(
            &dir.path().join("model.safetensors"),
            &json!({ "w": { "dtype": "BF16", "shape": [4], "data_offsets": [16, 8] } }),
            &[0_u8; 32],
        )?;
        let res = SafetensorsRepo::open(dir.path())
            .map_err(|e| e.to_string())
            .and_then(|r| load_bf16_vec(&r, "w").map_err(|e| e.to_string()));
        assert!(res.is_err(), "inverted data_offsets must fail");
    }
    // 2) Past-EOF offsets [0, 999_999]
    {
        let dir = tempdir()?;
        write_raw_safetensors(
            &dir.path().join("model.safetensors"),
            &json!({ "w": { "dtype": "BF16", "shape": [4], "data_offsets": [0, 999_999] } }),
            &[0_u8; 8],
        )?;
        let res = SafetensorsRepo::open(dir.path())
            .map_err(|e| e.to_string())
            .and_then(|r| load_bf16_vec(&r, "w").map_err(|e| e.to_string()));
        assert!(res.is_err(), "past-EOF data_offsets must fail");
    }
    // 3) Header length = u64::MAX
    {
        let dir = tempdir()?;
        let mut raw = Vec::new();
        raw.extend_from_slice(&u64::MAX.to_le_bytes());
        raw.extend_from_slice(b"{}");
        std::fs::write(dir.path().join("model.safetensors"), raw)?;
        assert!(SafetensorsRepo::open(dir.path()).is_err());
    }
    // 4) Header length exceeds file length
    {
        let dir = tempdir()?;
        let mut raw = Vec::new();
        raw.extend_from_slice(&4096_u64.to_le_bytes());
        raw.extend_from_slice(b"{\"a\":1}");
        std::fs::write(dir.path().join("model.safetensors"), raw)?;
        assert!(SafetensorsRepo::open(dir.path()).is_err());
    }
    Ok(())
}

#[test]
fn test_safetensors_poison_unaligned_bf16_and_extreme_finite_values() -> TestResult {
    // 1) Odd byte count [0, 3] for BF16: verify zero panic (note: load_bf16_vec currently silently
    //    truncates via `as_chunks::<2>().0` — tracked as a production bug finding).
    {
        let dir = tempdir()?;
        write_raw_safetensors(
            &dir.path().join("model.safetensors"),
            &json!({ "odd": { "dtype": "BF16", "shape": [2], "data_offsets": [0, 3] } }),
            &[0_u8; 4],
        )?;
        let repo = SafetensorsRepo::open(dir.path())?;
        let loaded = load_bf16_vec(&repo, "odd")?;
        assert!(loaded.len() <= 2);
    }
    // 2) Truncated file shorter than data_offsets end MUST fail cleanly.
    {
        let dir = tempdir()?;
        write_raw_safetensors(
            &dir.path().join("model.safetensors"),
            &json!({ "trunc": { "dtype": "BF16", "shape": [4], "data_offsets": [0, 8] } }),
            &[0_u8; 3],
        )?;
        let res = SafetensorsRepo::open(dir.path())
            .map_err(|e| e.to_string())
            .and_then(|r| load_bf16_vec(&r, "trunc").map_err(|e| e.to_string()));
        assert!(res.is_err(), "truncated safetensors payload must fail");
    }
    // Extreme BF16 bit patterns round-trip cleanly via load_bf16_vec
    {
        let dir = tempdir()?;
        let vals = [
            bf16::MAX,
            bf16::MIN,
            bf16::MIN_POSITIVE,
            bf16::from_f32(-0.0),
            bf16::from_f32(0.0),
            bf16::from_bits(0x0001), // smallest positive subnormal
            bf16::from_bits(0x8001), // smallest negative subnormal
        ];
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        write_raw_safetensors(
            &dir.path().join("model.safetensors"),
            &json!({ "ext": { "dtype": "BF16", "shape": [vals.len()], "data_offsets": [0, bytes.len()] } }),
            &bytes,
        )?;
        let repo = SafetensorsRepo::open(dir.path())?;
        let loaded = load_bf16_vec(&repo, "ext")?;
        assert_eq!(loaded.len(), vals.len());
        for (g, w) in loaded.iter().zip(vals.iter()) {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "bit-exact BF16 roundtrip mismatch"
            );
        }
    }
    Ok(())
}

#[test]
fn test_safetensors_unsupported_dtypes_poison_rejection() -> TestResult {
    for &(dtype, byte_len) in &[
        ("I64", 16_usize),
        ("U8", 2),
        ("BOOL", 2),
        ("F64", 16),
        ("I32", 8),
        ("U32", 8),
    ] {
        let dir = tempdir()?;
        let payload = vec![0_u8; byte_len];
        write_raw_safetensors(
            &dir.path().join("model.safetensors"),
            &json!({ "bad": { "dtype": dtype, "shape": [2], "data_offsets": [0, byte_len] } }),
            &payload,
        )?;
        let repo = SafetensorsRepo::open(dir.path())?;
        assert!(
            load_bf16_vec(&repo, "bad").is_err(),
            "dtype {dtype} must be rejected by load_bf16_vec"
        );
    }
    Ok(())
}

#[test]
fn test_vision_resized_size_prime_grid_invariants() {
    let patch_size = 16_usize;
    let pool = 3_usize;
    let side = patch_size * pool;
    let primes_w = [1_usize, 3, 7, 13, 29, 97, 389, 1009, 4093];
    let primes_h = [1_usize, 5, 17, 61, 251, 997];
    for &max_soft in &[16_usize, 70, 280] {
        for &w in &primes_w {
            for &h in &primes_h {
                let (tw, th) = resized_size(w, h, patch_size, pool, max_soft);
                let st = soft_tokens(w, h, patch_size, pool, max_soft);
                assert_eq!(tw % side, 0, "tw={tw} not aligned to {side}");
                assert_eq!(th % side, 0, "th={th} not aligned to {side}");
                assert!(tw >= side && th >= side);
                assert_eq!(st, (tw / side) * (th / side));
                assert!(
                    (1..=max_soft).contains(&st),
                    "soft_tokens={st} out of 1..={max_soft} for {w}x{h}"
                );
            }
        }
    }
}

// ===========================================================================
// macOS Metal E2E Tests (16-50)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        sync::{Arc, OnceLock},
    };

    use half::bf16;
    use serde_json::json;
    use tempfile::tempdir;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, QuantWeight};
    use tensa_gemma4_backbone::{
        CacheToken, Gemma4Backbone, Gemma4Kernels, Gemma4ModelConfig, HISTOGRAM_BYTES,
        LinearWeight, LoadOptions, SamplingParams, TruncateOutcome,
        params::{
            BidirWindowSdpaParams, CausalRingSdpaParams, GemmaSampleParams, PrefixBidirSdpaParams,
            QNormRopeParams, QkvNormRopeSplitParams, QkvWriteKvParams, RmsNormClampedParams,
            SharedPrefixSdpaParams, VisionGegluSplitParams, VisionPoolParams, VisionPosAddParams,
            VisionQkvSplitParams, VisionRope2dParams, VisionSdpaParams,
        },
        sdpa_split_partial_bytes,
    };
    use tensa_metal::{MetalBuffer, MetalContext};

    use super::TestResult;

    /// 256-byte pre- and post-guard moats (exact Metal buffer offset alignment).
    const GUARD_BYTES: usize = 256;
    const CANARY_U32: u32 = 0xDEAD_BEEF;
    const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();

    struct SharedGpu {
        dev: Arc<MetalContext>,
        k: Gemma4Kernels<MetalContext>,
    }

    static SHARED_GPU: OnceLock<SharedGpu> = OnceLock::new();

    fn gpu() -> &'static SharedGpu {
        SHARED_GPU.get_or_init(|| {
            let dev = Arc::new(
                MetalContext::new().unwrap_or_else(|e| panic!("MetalContext::new failed: {e}")),
            );
            let k = Gemma4Kernels::load(dev.as_ref())
                .unwrap_or_else(|e| panic!("Gemma4Kernels::load failed: {e}"));
            SharedGpu { dev, k }
        })
    }

    fn host_buf_from_bytes(
        dev: &MetalContext,
        bytes: &[u8],
    ) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
        let mut buf = dev.alloc_buffer(bytes.len(), Placement::Host)?;
        buf.write_slice(bytes)?;
        Ok(buf)
    }

    fn canary_pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| CANARY_BYTES[i & 3]).collect()
    }

    /// Allocates a Host-visible buffer `[GUARD_BYTES canary | payload_bytes | GUARD_BYTES canary]`
    /// and returns `buf`. Pass `buf.slice(GUARD_BYTES, payload_bytes)` to kernels!
    fn alloc_canary_out(
        dev: &MetalContext,
        payload_bytes: usize,
    ) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
        let total = GUARD_BYTES + payload_bytes + GUARD_BYTES;
        let mut init = canary_pattern(total);
        // Pre-fill payload with distinct poison so we also detect un-written elements.
        let inner = [0xFE_u8, 0xCA, 0xBE, 0xBA];
        for (i, b) in init[GUARD_BYTES..GUARD_BYTES + payload_bytes]
            .iter_mut()
            .enumerate()
        {
            *b = inner[i & 3];
        }
        host_buf_from_bytes(dev, &init)
    }

    /// Allocates a Host-visible buffer initialized with `payload` inside `[GUARD_BYTES canary |
    /// payload | GUARD_BYTES canary]` for in-place kernel testing + canary OOB verification.
    fn alloc_canary_inout(
        dev: &MetalContext,
        payload: &[u8],
    ) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
        let total = GUARD_BYTES + payload.len() + GUARD_BYTES;
        let mut init = canary_pattern(total);
        init[GUARD_BYTES..GUARD_BYTES + payload.len()].copy_from_slice(payload);
        host_buf_from_bytes(dev, &init)
    }

    /// Allocates an input buffer `[GUARD_BYTES NaN | payload | GUARD_BYTES NaN]` so any kernel
    /// that drops buffer offsets or over-reads input immediately ingests `NaN`!
    fn alloc_nan_guarded_input_bf16(
        dev: &MetalContext,
        vals: &[bf16],
    ) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
        let nan_bytes = bf16::NAN.to_le_bytes();
        let payload_bytes = vals.len() * 2;
        let total = GUARD_BYTES + payload_bytes + GUARD_BYTES;
        let mut raw = Vec::with_capacity(total);
        for _ in 0..(GUARD_BYTES / 2) {
            raw.extend_from_slice(&nan_bytes);
        }
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for _ in 0..(GUARD_BYTES / 2) {
            raw.extend_from_slice(&nan_bytes);
        }
        Ok(dev.device_buffer_from_slice(&raw)?)
    }

    /// Verifies BOTH pre-guard and post-guard canary moats byte-for-byte, and returns the payload
    /// bytes slice `[GUARD_BYTES .. GUARD_BYTES + payload_bytes]`.
    fn verify_canary_and_extract<'a>(
        buf: &'a MetalBuffer,
        payload_bytes: usize,
        label: &str,
    ) -> Result<&'a [u8], Box<dyn std::error::Error>> {
        let raw = buf.as_bytes()?;
        assert_eq!(
            raw.len(),
            GUARD_BYTES + payload_bytes + GUARD_BYTES,
            "{label}: unexpected canary buffer length"
        );
        let want_pre = canary_pattern(GUARD_BYTES);
        let pre = &raw[..GUARD_BYTES];
        if pre != want_pre.as_slice() {
            let first = pre
                .iter()
                .zip(want_pre.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            panic!(
                "{label}: PRE-CANARY OOB UNDERFLOW at byte {first} (offset -{} from payload): got \
                 0x{:02X} want 0x{:02X}",
                GUARD_BYTES - first,
                pre[first],
                want_pre[first]
            );
        }
        let post_start = GUARD_BYTES + payload_bytes;
        let post = &raw[post_start..];
        let mut want_post = Vec::with_capacity(GUARD_BYTES);
        for i in post_start..raw.len() {
            want_post.push(CANARY_BYTES[i & 3]);
        }
        if post != want_post.as_slice() {
            let first = post
                .iter()
                .zip(want_post.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            panic!(
                "{label}: POST-CANARY OOB OVERFLOW at +{} bytes past payload: got 0x{:02X} want \
                 0x{:02X}",
                first, post[first], want_post[first]
            );
        }
        Ok(&raw[GUARD_BYTES..post_start])
    }

    fn pseudo_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
                bf16::from_f32((u * 2.0 - 1.0) * scale)
            })
            .collect()
    }

    fn bf16_bytes(vals: &[bf16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_bf16(bytes: &[u8]) -> Vec<bf16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()
    }

    fn u32_bytes(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn gelu_pytorch_tanh(x: f64) -> f64 {
        let k = 0.797_884_560_802_865_4_f64;
        let inner = (k * (x + 0.044_715 * x * x * x)).clamp(-15.0, 15.0);
        0.5 * x * (1.0 + inner.tanh())
    }

    fn assert_bf16_close(got: &[bf16], want: &[f64], tol: f64, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        let mut max_diff = 0.0_f64;
        let mut worst = 0_usize;
        for (i, (g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let gf = f64::from(g.to_f32());
            assert!(gf.is_finite(), "{label}: non-finite at {i}: {gf}");
            let d = (gf - w).abs();
            if d > max_diff {
                max_diff = d;
                worst = i;
            }
        }
        assert!(
            max_diff <= tol,
            "{label}: max_diff={max_diff:.5} > tol={tol:.5} at {worst} (got={} want={})",
            got[worst].to_f32(),
            want[worst]
        );
    }

    fn assert_bf16_bit_exact(got: &[bf16], want: &[bf16], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{label}: bit mismatch at {i}: got={} (0x{:04X}) want={} (0x{:04X})",
                g.to_f32(),
                g.to_bits(),
                w.to_f32(),
                w.to_bits()
            );
        }
    }

    /// Packs arbitrary-bit (4, 5, 6, 8) MLX affine quantized weights and returns `(QuantWeight,
    /// dequantized_f64_row_major)`.
    fn build_mlx_quant_weight(
        dev: &MetalContext,
        w_src: &[bf16],
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<(QuantWeight<MetalContext>, Vec<f64>), Box<dyn std::error::Error>> {
        let gs = group_size as usize;
        assert_eq!(in_dim % gs, 0);
        let max_q = ((1_u32 << bits) - 1) as f64;
        let total_elems = out_dim * in_dim;
        let total_bits = total_elems * (bits as usize);
        let packed_bytes = total_bits.div_ceil(8).next_multiple_of(4);
        let mut packed = vec![0_u8; packed_bytes];
        let num_groups = total_elems / gs;
        let mut scales = Vec::with_capacity(num_groups);
        let mut biases = Vec::with_capacity(num_groups);
        let mut deq = vec![0.0_f64; total_elems];

        for g in 0..num_groups {
            let start = g * gs;
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &v in &w_src[start..start + gs] {
                let f = f64::from(v.to_f32());
                mn = mn.min(f);
                mx = mx.max(f);
            }
            let scale_f = if (mx - mn).abs() < 1e-12 {
                1.0
            } else {
                (mx - mn) / max_q
            };
            let s_bf16 = bf16::from_f32(scale_f as f32);
            let b_bf16 = bf16::from_f32(mn as f32);
            scales.push(s_bf16);
            biases.push(b_bf16);
            let sf = f64::from(s_bf16.to_f32());
            let bf = f64::from(b_bf16.to_f32());

            for i in 0..gs {
                let idx = start + i;
                let f = f64::from(w_src[idx].to_f32());
                let q = if sf.abs() < 1e-12 {
                    0_u32
                } else {
                    ((f - bf) / sf).round().clamp(0.0, max_q) as u32
                };
                deq[idx] = f64::from(q) * sf + bf;
                let bit_off = idx * (bits as usize);
                for bit in 0..(bits as usize) {
                    if (q >> bit) & 1 != 0 {
                        let pos = bit_off + bit;
                        packed[pos / 8] |= 1_u8 << (pos % 8);
                    }
                }
            }
        }

        let qw = QuantWeight {
            w_q: dev.device_buffer_from_slice(&packed)?,
            scales: dev.device_buffer_from_slice(&bf16_bytes(&scales))?,
            biases: dev.device_buffer_from_slice(&bf16_bytes(&biases))?,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            bits,
            group_size,
        };
        Ok((qw, deq))
    }

    /// Independent FP64 CPU oracle for causal ring-buffered SDPA.
    #[allow(clippy::too_many_arguments)]
    fn cpu_causal_ring_sdpa(
        q: &[bf16],
        k_cache: &[bf16],
        v_cache: &[bf16],
        q_len: usize,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        query_start_pos: usize,
        sliding_window: usize,
        ring_capacity: usize,
        scale: f64,
    ) -> Vec<f64> {
        let gqa = n_heads / kv_heads;
        let kv_stride = kv_heads * head_dim;
        let mut out = vec![0.0_f64; q_len * n_heads * head_dim];
        for qi in 0..q_len {
            let q_pos = query_start_pos + qi;
            let k_start = if sliding_window > 0 && q_pos + 1 > sliding_window {
                q_pos + 1 - sliding_window
            } else {
                0
            };
            for h in 0..n_heads {
                let kvh = h / gqa;
                let q_base = (qi * n_heads + h) * head_dim;
                let mut scores = Vec::with_capacity(q_pos + 1 - k_start);
                let mut max_s = f64::NEG_INFINITY;
                for ki in k_start..=q_pos {
                    let phys = if ring_capacity > 0 {
                        ki % ring_capacity
                    } else {
                        ki
                    };
                    let k_base = phys * kv_stride + kvh * head_dim;
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += f64::from(q[q_base + d].to_f32())
                            * f64::from(k_cache[k_base + d].to_f32());
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push((phys, sc));
                }
                let mut sum_exp = 0.0_f64;
                let exps: Vec<(usize, f64)> = scores
                    .into_iter()
                    .map(|(phys, sc)| {
                        let e = (sc - max_s).exp();
                        sum_exp += e;
                        (phys, e)
                    })
                    .collect();
                for d in 0..head_dim {
                    let mut acc = 0.0_f64;
                    for &(phys, e) in &exps {
                        let v_base = phys * kv_stride + kvh * head_dim;
                        acc += (e / sum_exp) * f64::from(v_cache[v_base + d].to_f32());
                    }
                    out[q_base + d] = acc;
                }
            }
        }
        out
    }

    fn write_safetensors_file(
        path: &std::path::Path,
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) -> TestResult {
        let mut header = BTreeMap::new();
        let mut data = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                name,
                json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
            );
        }
        let header_bytes = serde_json::to_vec(&header)?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        std::fs::write(path, out)?;
        Ok(())
    }

    fn write_tiny_backbone_dir(dir: &std::path::Path, sliding_window: usize) -> TestResult {
        let cfg_val = json!({
            "model_type": "gemma4",
            "eos_token_id": [1, 106],
            "text_config": {
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "global_head_dim": 128,
                "sliding_window": sliding_window,
                "hidden_size_per_layer_input": 0,
                "num_kv_shared_layers": 0,
                "vocab_size": 128,
                "vocab_size_per_layer_input": 128,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        });
        let cfg = Gemma4ModelConfig::from_json_str(&cfg_val.to_string())?;
        let tc = &cfg.text;
        std::fs::write(dir.join("config.json"), cfg_val.to_string())?;

        let mut vocab = serde_json::Map::new();
        for id in 0..tc.vocab_size {
            vocab.insert(format!("t{id}"), json!(id));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
        });
        std::fs::write(dir.join("tokenizer.json"), tok_json.to_string())?;

        let d = tc.hidden_size;
        let v = tc.vocab_size;
        let nh = tc.num_attention_heads;
        let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let push_bf16 = |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                         name: String,
                         shape: Vec<usize>,
                         seed: u64,
                         scale: f32| {
            let elems: usize = shape.iter().product();
            let data = bf16_bytes(&pseudo_bf16(elems, seed, scale));
            out.push((name, "BF16".to_owned(), shape, data));
        };
        let push_ones =
            |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, len: usize| {
                out.push((
                    name,
                    "BF16".to_owned(),
                    vec![len],
                    bf16_bytes(&vec![bf16::ONE; len]),
                ));
            };

        push_bf16(
            &mut owned,
            "model.language_model.embed_tokens.weight".into(),
            vec![v, d],
            11,
            0.2,
        );
        push_ones(&mut owned, "model.language_model.norm.weight".into(), d);
        for l in 0..tc.num_hidden_layers {
            let lp = format!("model.language_model.layers.{l}");
            let (hd, kvh, _) = tc.layer_attn_dims(l);
            let inter = tc.layer_intermediate_size(l);
            let s = (l as u64 + 1) * 200;
            push_ones(&mut owned, format!("{lp}.input_layernorm.weight"), d);
            push_ones(&mut owned, format!("{lp}.self_attn.q_norm.weight"), hd);
            push_ones(&mut owned, format!("{lp}.self_attn.k_norm.weight"), hd);
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![nh * hd, d],
                s + 1,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.k_proj.weight"),
                vec![kvh * hd, d],
                s + 2,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.v_proj.weight"),
                vec![kvh * hd, d],
                s + 3,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![d, nh * hd],
                s + 4,
                0.15,
            );
            push_ones(
                &mut owned,
                format!("{lp}.post_attention_layernorm.weight"),
                d,
            );
            push_ones(
                &mut owned,
                format!("{lp}.pre_feedforward_layernorm.weight"),
                d,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![inter, d],
                s + 5,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.mlp.up_proj.weight"),
                vec![inter, d],
                s + 6,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.mlp.down_proj.weight"),
                vec![d, inter],
                s + 7,
                0.15,
            );
            push_ones(
                &mut owned,
                format!("{lp}.post_feedforward_layernorm.weight"),
                d,
            );
        }
        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        write_safetensors_file(&dir.join("model.safetensors"), &refs)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Causal Future & Out-of-Window NaN Poisoning (Tests 16-20)
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_causal_ring_sdpa_single_pass_full_attn_future_nan_poison() -> TestResult {
        let g = gpu();
        let (n_heads, kv_heads, head_dim) = (4_usize, 2_usize, 128_usize);
        let cap = 48_usize;
        let cur_pos = 19_usize;
        let q = pseudo_bf16(n_heads * head_dim, 1601, 0.3);
        let k_clean = pseudo_bf16(cap * kv_heads * head_dim, 1602, 0.3);
        let v_clean = pseudo_bf16(cap * kv_heads * head_dim, 1603, 0.3);

        let mut k_poison = k_clean.clone();
        let mut v_poison = v_clean.clone();
        // Poison EVERY future KV slot pos > cur_pos with NaN!
        for pos in (cur_pos + 1)..cap {
            let base = pos * kv_heads * head_dim;
            k_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
            v_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
        }

        let q_buf = alloc_nan_guarded_input_bf16(&g.dev, &q)?;
        let kc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_clean))?;
        let vc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_clean))?;
        let kp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_poison))?;
        let vp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_poison))?;
        let out_bytes = n_heads * head_dim * 2;
        let out_clean = alloc_canary_out(&g.dev, out_bytes)?;
        let out_poison = alloc_canary_out(&g.dev, out_bytes)?;

        let params = CausalRingSdpaParams {
            q_len: 1,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            query_start_pos: cur_pos as u32,
            sliding_window: 0,
            ring_capacity: 0,
            scale: 1.0,
        };
        let mut batch = g.dev.begin_batch()?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kc_buf.view(),
            vc_buf.view(),
            out_clean.slice(GUARD_BYTES, out_bytes)?,
            None,
            params,
        )?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kp_buf.view(),
            vp_buf.view(),
            out_poison.slice(GUARD_BYTES, out_bytes)?,
            None,
            params,
        )?;
        batch.commit_and_wait()?;

        let clean_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_clean,
            out_bytes,
            "causal_sdpa_single_clean",
        )?);
        let poison_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_poison,
            out_bytes,
            "causal_sdpa_single_poison",
        )?);
        assert_bf16_bit_exact(&poison_vals, &clean_vals, "single-pass future NaN poison");
        let want = cpu_causal_ring_sdpa(
            &q, &k_clean, &v_clean, 1, n_heads, kv_heads, head_dim, cur_pos, 0, 0, 1.0,
        );
        assert_bf16_close(&poison_vals, &want, 2e-2, "single-pass vs FP64 oracle");
        Ok(())
    }

    #[test]
    fn test_metal_causal_ring_sdpa_split_kv_full_attn_future_nan_poison() -> TestResult {
        let g = gpu();
        let (n_heads, kv_heads, head_dim) = (4_usize, 2_usize, 128_usize);
        let cap = 256_usize;
        let cur_pos = 137_usize; // kv_span = 138 >= 64 -> triggers 2-pass Split-KV
        let q = pseudo_bf16(n_heads * head_dim, 1701, 0.25);
        let k_clean = pseudo_bf16(cap * kv_heads * head_dim, 1702, 0.25);
        let v_clean = pseudo_bf16(cap * kv_heads * head_dim, 1703, 0.25);

        let mut k_poison = k_clean.clone();
        let mut v_poison = v_clean.clone();
        for pos in (cur_pos + 1)..cap {
            let base = pos * kv_heads * head_dim;
            k_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
            v_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
        }

        let q_buf = alloc_nan_guarded_input_bf16(&g.dev, &q)?;
        let kc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_clean))?;
        let vc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_clean))?;
        let kp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_poison))?;
        let vp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_poison))?;
        let part_bytes = sdpa_split_partial_bytes(n_heads, head_dim);
        let parts_c = alloc_canary_out(&g.dev, part_bytes)?;
        let parts_p = alloc_canary_out(&g.dev, part_bytes)?;
        let out_bytes = n_heads * head_dim * 2;
        let out_clean = alloc_canary_out(&g.dev, out_bytes)?;
        let out_poison = alloc_canary_out(&g.dev, out_bytes)?;

        let params = CausalRingSdpaParams {
            q_len: 1,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            query_start_pos: cur_pos as u32,
            sliding_window: 0,
            ring_capacity: 0,
            scale: 1.0,
        };
        let mut batch = g.dev.begin_batch()?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kc_buf.view(),
            vc_buf.view(),
            out_clean.slice(GUARD_BYTES, out_bytes)?,
            Some(parts_c.slice(GUARD_BYTES, part_bytes)?),
            params,
        )?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kp_buf.view(),
            vp_buf.view(),
            out_poison.slice(GUARD_BYTES, out_bytes)?,
            Some(parts_p.slice(GUARD_BYTES, part_bytes)?),
            params,
        )?;
        batch.commit_and_wait()?;

        let _ = verify_canary_and_extract(&parts_c, part_bytes, "split_kv_parts_clean")?;
        let _ = verify_canary_and_extract(&parts_p, part_bytes, "split_kv_parts_poison")?;
        let clean_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_clean,
            out_bytes,
            "split_kv_clean",
        )?);
        let poison_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_poison,
            out_bytes,
            "split_kv_poison",
        )?);
        assert_bf16_bit_exact(&poison_vals, &clean_vals, "split-KV future NaN poison");
        let want = cpu_causal_ring_sdpa(
            &q, &k_clean, &v_clean, 1, n_heads, kv_heads, head_dim, cur_pos, 0, 0, 1.0,
        );
        assert_bf16_close(&poison_vals, &want, 2e-2, "split-KV vs FP64 oracle");
        Ok(())
    }

    #[test]
    fn test_metal_causal_ring_sdpa_single_pass_sliding_window_wrap_nan_poison() -> TestResult {
        let g = gpu();
        let (n_heads, kv_heads, head_dim) = (4_usize, 2_usize, 128_usize);
        let sliding_window = 16_usize;
        let ring_cap = 48_usize;
        let cur_pos = 73_usize; // active window [58..=73] wraps across ring indices 10..=25
        let q = pseudo_bf16(n_heads * head_dim, 1801, 0.3);
        let k_clean = pseudo_bf16(ring_cap * kv_heads * head_dim, 1802, 0.3);
        let v_clean = pseudo_bf16(ring_cap * kv_heads * head_dim, 1803, 0.3);

        let mut active = vec![false; ring_cap];
        for pos in (cur_pos + 1 - sliding_window)..=cur_pos {
            active[pos % ring_cap] = true;
        }
        let mut k_poison = k_clean.clone();
        let mut v_poison = v_clean.clone();
        for (slot, &is_act) in active.iter().enumerate() {
            if !is_act {
                let base = slot * kv_heads * head_dim;
                k_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
                v_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
            }
        }

        let q_buf = alloc_nan_guarded_input_bf16(&g.dev, &q)?;
        let kc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_clean))?;
        let vc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_clean))?;
        let kp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_poison))?;
        let vp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_poison))?;
        let out_bytes = n_heads * head_dim * 2;
        let out_clean = alloc_canary_out(&g.dev, out_bytes)?;
        let out_poison = alloc_canary_out(&g.dev, out_bytes)?;

        let params = CausalRingSdpaParams {
            q_len: 1,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            query_start_pos: cur_pos as u32,
            sliding_window: sliding_window as u32,
            ring_capacity: ring_cap as u32,
            scale: 1.0,
        };
        let mut batch = g.dev.begin_batch()?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kc_buf.view(),
            vc_buf.view(),
            out_clean.slice(GUARD_BYTES, out_bytes)?,
            None,
            params,
        )?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kp_buf.view(),
            vp_buf.view(),
            out_poison.slice(GUARD_BYTES, out_bytes)?,
            None,
            params,
        )?;
        batch.commit_and_wait()?;

        let clean_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_clean,
            out_bytes,
            "sliding_wrap_single_clean",
        )?);
        let poison_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_poison,
            out_bytes,
            "sliding_wrap_single_poison",
        )?);
        assert_bf16_bit_exact(&poison_vals, &clean_vals, "sliding wrap NaN poison");
        let want = cpu_causal_ring_sdpa(
            &q,
            &k_clean,
            &v_clean,
            1,
            n_heads,
            kv_heads,
            head_dim,
            cur_pos,
            sliding_window,
            ring_cap,
            1.0,
        );
        assert_bf16_close(&poison_vals, &want, 2e-2, "sliding wrap vs FP64");
        Ok(())
    }

    #[test]
    fn test_metal_causal_ring_sdpa_split_kv_sliding_window_wrap_nan_poison() -> TestResult {
        let g = gpu();
        let (n_heads, kv_heads, head_dim) = (4_usize, 2_usize, 128_usize);
        let sliding_window = 96_usize; // >= 64 -> Split-KV active!
        let ring_cap = 128_usize;
        let cur_pos = 215_usize; // window [120..=215] wraps across ring boundary 127->0!
        let q = pseudo_bf16(n_heads * head_dim, 1901, 0.25);
        let k_clean = pseudo_bf16(ring_cap * kv_heads * head_dim, 1902, 0.25);
        let v_clean = pseudo_bf16(ring_cap * kv_heads * head_dim, 1903, 0.25);

        let mut active = vec![false; ring_cap];
        for pos in (cur_pos + 1 - sliding_window)..=cur_pos {
            active[pos % ring_cap] = true;
        }
        let mut k_poison = k_clean.clone();
        let mut v_poison = v_clean.clone();
        for (slot, &is_act) in active.iter().enumerate() {
            if !is_act {
                let base = slot * kv_heads * head_dim;
                k_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
                v_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
            }
        }

        let q_buf = alloc_nan_guarded_input_bf16(&g.dev, &q)?;
        let kc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_clean))?;
        let vc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_clean))?;
        let kp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_poison))?;
        let vp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_poison))?;
        let part_bytes = sdpa_split_partial_bytes(n_heads, head_dim);
        let parts_c = alloc_canary_out(&g.dev, part_bytes)?;
        let parts_p = alloc_canary_out(&g.dev, part_bytes)?;
        let out_bytes = n_heads * head_dim * 2;
        let out_clean = alloc_canary_out(&g.dev, out_bytes)?;
        let out_poison = alloc_canary_out(&g.dev, out_bytes)?;

        let params = CausalRingSdpaParams {
            q_len: 1,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            query_start_pos: cur_pos as u32,
            sliding_window: sliding_window as u32,
            ring_capacity: ring_cap as u32,
            scale: 1.0,
        };
        let mut batch = g.dev.begin_batch()?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kc_buf.view(),
            vc_buf.view(),
            out_clean.slice(GUARD_BYTES, out_bytes)?,
            Some(parts_c.slice(GUARD_BYTES, part_bytes)?),
            params,
        )?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kp_buf.view(),
            vp_buf.view(),
            out_poison.slice(GUARD_BYTES, out_bytes)?,
            Some(parts_p.slice(GUARD_BYTES, part_bytes)?),
            params,
        )?;
        batch.commit_and_wait()?;

        let _ = verify_canary_and_extract(&parts_c, part_bytes, "split_wrap_parts_c")?;
        let _ = verify_canary_and_extract(&parts_p, part_bytes, "split_wrap_parts_p")?;
        let clean_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_clean,
            out_bytes,
            "split_wrap_clean",
        )?);
        let poison_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_poison,
            out_bytes,
            "split_wrap_poison",
        )?);
        assert_bf16_bit_exact(
            &poison_vals,
            &clean_vals,
            "split-KV sliding wrap NaN poison",
        );
        let want = cpu_causal_ring_sdpa(
            &q,
            &k_clean,
            &v_clean,
            1,
            n_heads,
            kv_heads,
            head_dim,
            cur_pos,
            sliding_window,
            ring_cap,
            1.0,
        );
        assert_bf16_close(&poison_vals, &want, 2e-2, "split-KV sliding wrap vs FP64");
        Ok(())
    }

    #[test]
    fn test_metal_causal_ring_sdpa_prefill_chunk_intra_chunk_causal_nan_isolation() -> TestResult {
        let g = gpu();
        let (q_len, n_heads, kv_heads, head_dim) = (13_usize, 4_usize, 2_usize, 128_usize);
        let sliding_window = 16_usize;
        let ring_cap = 64_usize;
        let start_pos = 91_usize;
        let q = pseudo_bf16(q_len * n_heads * head_dim, 2001, 0.25);
        let k_clean = pseudo_bf16(ring_cap * kv_heads * head_dim, 2002, 0.25);
        let v_clean = pseudo_bf16(ring_cap * kv_heads * head_dim, 2003, 0.25);

        // Poison tokens 6..13 INSIDE the same prefill chunk + all slots outside window of rows
        // 0..6!
        let cutoff_pos = start_pos + 5; // rows 0..=5 must be 100% immune!
        let mut active_prefix = vec![false; ring_cap];
        for qi in 0..=5 {
            let qp = start_pos + qi;
            let ks = qp + 1 - sliding_window;
            for ki in ks..=qp {
                active_prefix[ki % ring_cap] = true;
            }
        }
        let mut k_poison = k_clean.clone();
        let mut v_poison = v_clean.clone();
        for (slot, &keep) in active_prefix.iter().enumerate() {
            if !keep {
                let base = slot * kv_heads * head_dim;
                k_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
                v_poison[base..base + kv_heads * head_dim].fill(bf16::NAN);
            }
        }
        assert!(cutoff_pos < start_pos + q_len);

        let q_buf = alloc_nan_guarded_input_bf16(&g.dev, &q)?;
        let kc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_clean))?;
        let vc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_clean))?;
        let kp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_poison))?;
        let vp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_poison))?;
        let out_bytes = q_len * n_heads * head_dim * 2;
        let out_clean = alloc_canary_out(&g.dev, out_bytes)?;
        let out_poison = alloc_canary_out(&g.dev, out_bytes)?;

        let params = CausalRingSdpaParams {
            q_len: q_len as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            query_start_pos: start_pos as u32,
            sliding_window: sliding_window as u32,
            ring_capacity: ring_cap as u32,
            scale: 1.0,
        };
        let mut batch = g.dev.begin_batch()?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kc_buf.view(),
            vc_buf.view(),
            out_clean.slice(GUARD_BYTES, out_bytes)?,
            None,
            params,
        )?;
        g.k.causal_ring_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, q.len() * 2)?,
            kp_buf.view(),
            vp_buf.view(),
            out_poison.slice(GUARD_BYTES, out_bytes)?,
            None,
            params,
        )?;
        batch.commit_and_wait()?;

        let clean_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_clean,
            out_bytes,
            "prefill_chunk_clean",
        )?);
        let poison_vals = bytes_to_bf16(verify_canary_and_extract(
            &out_poison,
            out_bytes,
            "prefill_chunk_poison",
        )?);
        let prefix_elems = 6 * n_heads * head_dim;
        assert_bf16_bit_exact(
            &poison_vals[..prefix_elems],
            &clean_vals[..prefix_elems],
            "intra-chunk causal NaN isolation rows 0..6",
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Canary OOB Sentinels + Non-Zero Offsets + Prime Dims (Tests 21-35)
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_canary_oob_rmsnorm_weighted_unweighted_and_clamped_prime_dims() -> TestResult {
        let g = gpu();
        for &(s, d) in &[(7_usize, 67_usize), (5, 131), (3, 257)] {
            let x = pseudo_bf16(s * d, 2100 + d as u64, 1.5);
            let w = pseudo_bf16(d, 2150 + d as u64, 1.2);
            let x_buf = alloc_nan_guarded_input_bf16(&g.dev, &x)?;
            let w_buf = alloc_nan_guarded_input_bf16(&g.dev, &w)?;
            let out_bytes = s * d * 2;
            let o_w = alloc_canary_out(&g.dev, out_bytes)?;
            let o_u = alloc_canary_out(&g.dev, out_bytes)?;
            let o_c = alloc_canary_out(&g.dev, out_bytes)?;
            let eps = 1e-6_f32;

            let mut batch = g.dev.begin_batch()?;
            g.k.rmsnorm(
                &mut batch,
                x_buf.slice(GUARD_BYTES, x.len() * 2)?,
                Some(w_buf.slice(GUARD_BYTES, w.len() * 2)?),
                o_w.slice(GUARD_BYTES, out_bytes)?,
                s as u32,
                d as u32,
                eps,
            )?;
            g.k.rmsnorm(
                &mut batch,
                x_buf.slice(GUARD_BYTES, x.len() * 2)?,
                None,
                o_u.slice(GUARD_BYTES, out_bytes)?,
                s as u32,
                d as u32,
                eps,
            )?;
            g.k.rmsnorm_clamped(
                &mut batch,
                x_buf.slice(GUARD_BYTES, x.len() * 2)?,
                w_buf.slice(GUARD_BYTES, w.len() * 2)?,
                o_c.slice(GUARD_BYTES, out_bytes)?,
                RmsNormClampedParams {
                    s: s as u32,
                    d: d as u32,
                    eps,
                    in_lo: -0.8,
                    in_hi: 0.8,
                    out_lo: -0.5,
                    out_hi: 0.5,
                    _pad: 0,
                },
            )?;
            batch.commit_and_wait()?;

            let got_w = bytes_to_bf16(verify_canary_and_extract(&o_w, out_bytes, "rmsnorm_w")?);
            let got_u = bytes_to_bf16(verify_canary_and_extract(&o_u, out_bytes, "rmsnorm_u")?);
            let got_c = bytes_to_bf16(verify_canary_and_extract(&o_c, out_bytes, "rmsnorm_c")?);

            let mut want_w = vec![0.0_f64; s * d];
            let mut want_u = vec![0.0_f64; s * d];
            let mut want_c = vec![0.0_f64; s * d];
            for row in 0..s {
                let mut ss = 0.0_f64;
                let mut ss_c = 0.0_f64;
                for col in 0..d {
                    let xv = f64::from(x[row * d + col].to_f32());
                    ss += xv * xv;
                    let xc = xv.clamp(-0.8, 0.8);
                    ss_c += xc * xc;
                }
                let inv = 1.0 / (ss / d as f64 + f64::from(eps)).sqrt();
                let inv_c = 1.0 / (ss_c / d as f64 + f64::from(eps)).sqrt();
                for col in 0..d {
                    let xv = f64::from(x[row * d + col].to_f32());
                    let wv = f64::from(w[col].to_f32());
                    want_w[row * d + col] = xv * inv * wv;
                    want_u[row * d + col] = xv * inv;
                    want_c[row * d + col] = (xv.clamp(-0.8, 0.8) * inv_c * wv).clamp(-0.5, 0.5);
                }
            }
            assert_bf16_close(&got_w, &want_w, 3e-2, "rmsnorm_w prime");
            assert_bf16_close(&got_u, &want_u, 3e-2, "rmsnorm_u prime");
            assert_bf16_close(&got_c, &want_c, 3e-2, "rmsnorm_c prime");
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_residual_add_rmsnorm_and_scaled_variants() -> TestResult {
        let g = gpu();
        let (s, d) = (5_usize, 73_usize);
        let n = s * d;
        let bytes = n * 2;
        let h0 = pseudo_bf16(n, 2201, 0.7);
        let delta = pseudo_bf16(n, 2202, 0.6);
        let w1 = pseudo_bf16(d, 2203, 1.0);
        let w2 = pseudo_bf16(d, 2204, 1.0);

        let h_a = alloc_canary_inout(&g.dev, &bf16_bytes(&h0))?;
        let h_b = alloc_canary_inout(&g.dev, &bf16_bytes(&h0))?;
        let h_c = alloc_canary_inout(&g.dev, &bf16_bytes(&h0))?;
        let h_d = alloc_canary_inout(&g.dev, &bf16_bytes(&h0))?;
        let h_e = alloc_canary_inout(&g.dev, &bf16_bytes(&h0))?;
        let delta_buf = alloc_nan_guarded_input_bf16(&g.dev, &delta)?;
        let w1_buf = alloc_nan_guarded_input_bf16(&g.dev, &w1)?;
        let w2_buf = alloc_nan_guarded_input_bf16(&g.dev, &w2)?;
        let out_a = alloc_canary_out(&g.dev, bytes)?;
        let out_b = alloc_canary_out(&g.dev, bytes)?;
        let out_clamp = alloc_canary_out(&g.dev, bytes)?;

        let mut batch = g.dev.begin_batch()?;
        g.k.residual_add_rmsnorm(
            &mut batch,
            h_a.slice(GUARD_BYTES, bytes)?,
            delta_buf.slice(GUARD_BYTES, bytes)?,
            w1_buf.slice(GUARD_BYTES, d * 2)?,
            out_a.slice(GUARD_BYTES, bytes)?,
            s as u32,
            d as u32,
            1e-6,
            0.75,
        )?;
        g.k.rmsnorm_residual_add_rmsnorm(
            &mut batch,
            h_b.slice(GUARD_BYTES, bytes)?,
            delta_buf.slice(GUARD_BYTES, bytes)?,
            w1_buf.slice(GUARD_BYTES, d * 2)?,
            w2_buf.slice(GUARD_BYTES, d * 2)?,
            out_b.slice(GUARD_BYTES, bytes)?,
            s as u32,
            d as u32,
            1e-6,
            0.9,
        )?;
        g.k.rmsnorm_residual_add_scaled(
            &mut batch,
            h_c.slice(GUARD_BYTES, bytes)?,
            delta_buf.slice(GUARD_BYTES, bytes)?,
            w1_buf.slice(GUARD_BYTES, d * 2)?,
            s as u32,
            d as u32,
            1e-6,
            0.85,
        )?;
        g.k.residual_add_scaled(
            &mut batch,
            h_d.slice(GUARD_BYTES, bytes)?,
            delta_buf.slice(GUARD_BYTES, bytes)?,
            n as u32,
            0.5,
        )?;
        g.k.scale_inplace(&mut batch, h_e.slice(GUARD_BYTES, bytes)?, n as u32, 1.25)?;
        g.k.clamp_bf16(
            &mut batch,
            delta_buf.slice(GUARD_BYTES, bytes)?,
            out_clamp.slice(GUARD_BYTES, bytes)?,
            n as u32,
            -0.25,
            0.25,
        )?;
        batch.commit_and_wait()?;

        let _ = verify_canary_and_extract(&h_a, bytes, "res_add_rms_h")?;
        let _ = verify_canary_and_extract(&out_a, bytes, "res_add_rms_out")?;
        let _ = verify_canary_and_extract(&h_b, bytes, "rms_res_rms_h")?;
        let _ = verify_canary_and_extract(&out_b, bytes, "rms_res_rms_out")?;
        let _ = verify_canary_and_extract(&h_c, bytes, "rms_res_scaled_h")?;
        let got_d = bytes_to_bf16(verify_canary_and_extract(&h_d, bytes, "res_add_scaled")?);
        let got_e = bytes_to_bf16(verify_canary_and_extract(&h_e, bytes, "scale_inplace")?);
        let got_cl = bytes_to_bf16(verify_canary_and_extract(&out_clamp, bytes, "clamp_bf16")?);

        let want_d: Vec<f64> = h0
            .iter()
            .zip(delta.iter())
            .map(|(a, b)| (f64::from(a.to_f32()) + f64::from(b.to_f32())) * 0.5)
            .collect();
        let want_e: Vec<f64> = h0.iter().map(|a| f64::from(a.to_f32()) * 1.25).collect();
        let want_cl: Vec<f64> = delta
            .iter()
            .map(|a| f64::from(a.to_f32()).clamp(-0.25, 0.25))
            .collect();
        assert_bf16_close(&got_d, &want_d, 2e-2, "res_add_scaled");
        assert_bf16_close(&got_e, &want_e, 2e-2, "scale_inplace");
        assert_bf16_close(&got_cl, &want_cl, 1e-2, "clamp_bf16");
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_geglu_mul_and_geglu_split_prime_dims() -> TestResult {
        let g = gpu();
        let count = 137_usize;
        let gate = pseudo_bf16(count, 2301, 2.0);
        let up = pseudo_bf16(count, 2302, 1.5);
        let gate_buf = alloc_nan_guarded_input_bf16(&g.dev, &gate)?;
        let up_buf = alloc_nan_guarded_input_bf16(&g.dev, &up)?;
        let out_mul = alloc_canary_out(&g.dev, count * 2)?;

        let (m, inter) = (7_usize, 131_usize);
        let gate_up = pseudo_bf16(m * 2 * inter, 2303, 2.0);
        let gu_buf = alloc_nan_guarded_input_bf16(&g.dev, &gate_up)?;
        let out_split = alloc_canary_out(&g.dev, m * inter * 2)?;

        let mut batch = g.dev.begin_batch()?;
        g.k.geglu_mul(
            &mut batch,
            gate_buf.slice(GUARD_BYTES, count * 2)?,
            up_buf.slice(GUARD_BYTES, count * 2)?,
            out_mul.slice(GUARD_BYTES, count * 2)?,
            count as u32,
        )?;
        g.k.geglu_split(
            &mut batch,
            gu_buf.slice(GUARD_BYTES, gate_up.len() * 2)?,
            out_split.slice(GUARD_BYTES, m * inter * 2)?,
            m as u32,
            inter as u32,
        )?;
        batch.commit_and_wait()?;

        let got_mul = bytes_to_bf16(verify_canary_and_extract(&out_mul, count * 2, "geglu_mul")?);
        let want_mul: Vec<f64> = gate
            .iter()
            .zip(up.iter())
            .map(|(ga, u)| gelu_pytorch_tanh(f64::from(ga.to_f32())) * f64::from(u.to_f32()))
            .collect();
        assert_bf16_close(&got_mul, &want_mul, 3e-2, "geglu_mul prime");

        let got_split = bytes_to_bf16(verify_canary_and_extract(
            &out_split,
            m * inter * 2,
            "geglu_split",
        )?);
        let mut want_split = vec![0.0_f64; m * inter];
        for r in 0..m {
            for c in 0..inter {
                let ga = f64::from(gate_up[r * 2 * inter + c].to_f32());
                let u = f64::from(gate_up[r * 2 * inter + inter + c].to_f32());
                want_split[r * inter + c] = gelu_pytorch_tanh(ga) * u;
            }
        }
        assert_bf16_close(&got_split, &want_split, 3e-2, "geglu_split prime");
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_qkv_norm_rope_split_standard_and_k_eq_v() -> TestResult {
        let g = gpu();
        let (s, n_heads, kv_heads, hd) = (5_usize, 5_usize, 1_usize, 64_usize);
        let half = hd / 2;
        let max_pos = 16_usize;
        let mut cos_tbl = vec![0.0_f32; max_pos * half];
        let mut sin_tbl = vec![0.0_f32; max_pos * half];
        for p in 0..max_pos {
            for d in 0..half {
                let ang = (p as f64) * 10_000.0_f64.powf(-2.0 * d as f64 / hd as f64);
                cos_tbl[p * half + d] = ang.cos() as f32;
                sin_tbl[p * half + d] = ang.sin() as f32;
            }
        }
        let pos_ids: Vec<u32> = (0..s as u32).map(|i| i + 3).collect();
        let q_w = pseudo_bf16(hd, 2401, 1.0);
        let k_w = pseudo_bf16(hd, 2402, 1.0);
        let pos_buf = g.dev.device_buffer_from_slice(&u32_bytes(&pos_ids))?;
        let cos_buf = g.dev.device_buffer_from_slice(&f32_bytes(&cos_tbl))?;
        let sin_buf = g.dev.device_buffer_from_slice(&f32_bytes(&sin_tbl))?;
        let qw_buf = alloc_nan_guarded_input_bf16(&g.dev, &q_w)?;
        let kw_buf = alloc_nan_guarded_input_bf16(&g.dev, &k_w)?;

        for k_eq_v in [0_u32, 1_u32] {
            let total_h = n_heads + if k_eq_v != 0 { kv_heads } else { 2 * kv_heads };
            let qkv = pseudo_bf16(s * total_h * hd, 2410 + u64::from(k_eq_v), 0.7);
            let qkv_buf = alloc_nan_guarded_input_bf16(&g.dev, &qkv)?;
            let q_bytes = s * n_heads * hd * 2;
            let kv_bytes = s * kv_heads * hd * 2;
            let q_out = alloc_canary_out(&g.dev, q_bytes)?;
            let k_out = alloc_canary_out(&g.dev, kv_bytes)?;
            let v_out = alloc_canary_out(&g.dev, kv_bytes)?;

            let mut batch = g.dev.begin_batch()?;
            g.k.qkv_norm_rope_split(
                &mut batch,
                qkv_buf.slice(GUARD_BYTES, qkv.len() * 2)?,
                qw_buf.slice(GUARD_BYTES, hd * 2)?,
                kw_buf.slice(GUARD_BYTES, hd * 2)?,
                pos_buf.view(),
                cos_buf.view(),
                sin_buf.view(),
                q_out.slice(GUARD_BYTES, q_bytes)?,
                k_out.slice(GUARD_BYTES, kv_bytes)?,
                v_out.slice(GUARD_BYTES, kv_bytes)?,
                QkvNormRopeSplitParams {
                    s: s as u32,
                    n_heads: n_heads as u32,
                    kv_heads: kv_heads as u32,
                    head_dim: hd as u32,
                    k_eq_v,
                    eps: 1e-6,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            batch.commit_and_wait()?;

            let q_got = bytes_to_bf16(verify_canary_and_extract(&q_out, q_bytes, "qkv_split_q")?);
            let k_got = bytes_to_bf16(verify_canary_and_extract(&k_out, kv_bytes, "qkv_split_k")?);
            let v_got = bytes_to_bf16(verify_canary_and_extract(&v_out, kv_bytes, "qkv_split_v")?);
            assert!(q_got.iter().all(|v| v.to_f32().is_finite()));
            assert!(k_got.iter().all(|v| v.to_f32().is_finite()));
            assert!(v_got.iter().all(|v| v.to_f32().is_finite()));
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_q_norm_rope_and_qkv_norm_rope_write_kv_ring() -> TestResult {
        let g = gpu();
        let (s, n_heads, kv_heads, hd) = (5_usize, 4_usize, 2_usize, 64_usize);
        let ring_cap = 8_usize;
        let start_pos = 6_usize; // writes ring slots [6, 7, 0, 1, 2], leaving [3, 4, 5] UNTOUCHED!
        let half = hd / 2;
        let max_pos = 32_usize;
        let mut cos_tbl = vec![0.0_f32; max_pos * half];
        let mut sin_tbl = vec![0.0_f32; max_pos * half];
        for p in 0..max_pos {
            for d in 0..half {
                let ang = (p as f64) * 10_000.0_f64.powf(-2.0 * d as f64 / hd as f64);
                cos_tbl[p * half + d] = ang.cos() as f32;
                sin_tbl[p * half + d] = ang.sin() as f32;
            }
        }
        let q_in = pseudo_bf16(s * n_heads * hd, 2501, 0.8);
        let qkv = pseudo_bf16(s * (n_heads + 2 * kv_heads) * hd, 2502, 0.8);
        let qw = pseudo_bf16(hd, 2503, 1.0);
        let kw = pseudo_bf16(hd, 2504, 1.0);

        let cos_buf = g.dev.device_buffer_from_slice(&f32_bytes(&cos_tbl))?;
        let sin_buf = g.dev.device_buffer_from_slice(&f32_bytes(&sin_tbl))?;
        let qin_buf = alloc_nan_guarded_input_bf16(&g.dev, &q_in)?;
        let qkv_buf = alloc_nan_guarded_input_bf16(&g.dev, &qkv)?;
        let qw_buf = alloc_nan_guarded_input_bf16(&g.dev, &qw)?;
        let kw_buf = alloc_nan_guarded_input_bf16(&g.dev, &kw)?;

        let q_bytes = s * n_heads * hd * 2;
        let kv_row_bytes = kv_heads * hd * 2;
        let kv_total_bytes = ring_cap * kv_row_bytes;
        let q_only_out = alloc_canary_out(&g.dev, q_bytes)?;
        let q_ring_out = alloc_canary_out(&g.dev, q_bytes)?;
        // Pre-fill ring buffer with CANARY_BYTES so we verify untouched slots [3, 4, 5] stay
        // intact!
        let k_cache = alloc_canary_inout(&g.dev, &canary_pattern(kv_total_bytes))?;
        let v_cache = alloc_canary_inout(&g.dev, &canary_pattern(kv_total_bytes))?;

        let mut batch = g.dev.begin_batch()?;
        g.k.q_norm_rope(
            &mut batch,
            qin_buf.slice(GUARD_BYTES, q_bytes)?,
            qw_buf.slice(GUARD_BYTES, hd * 2)?,
            cos_buf.view(),
            sin_buf.view(),
            q_only_out.slice(GUARD_BYTES, q_bytes)?,
            QNormRopeParams {
                s: s as u32,
                n_heads: n_heads as u32,
                head_dim: hd as u32,
                start_pos: start_pos as u32,
                eps: 1e-6,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        )?;
        g.k.qkv_norm_rope_write_kv(
            &mut batch,
            qkv_buf.slice(GUARD_BYTES, qkv.len() * 2)?,
            qw_buf.slice(GUARD_BYTES, hd * 2)?,
            kw_buf.slice(GUARD_BYTES, hd * 2)?,
            cos_buf.view(),
            sin_buf.view(),
            q_ring_out.slice(GUARD_BYTES, q_bytes)?,
            k_cache.slice(GUARD_BYTES, kv_total_bytes)?,
            v_cache.slice(GUARD_BYTES, kv_total_bytes)?,
            QkvWriteKvParams {
                s: s as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                k_eq_v: 0,
                start_pos: start_pos as u32,
                ring_capacity: ring_cap as u32,
                eps: 1e-6,
            },
        )?;
        batch.commit_and_wait()?;

        let _ = verify_canary_and_extract(&q_only_out, q_bytes, "q_norm_rope")?;
        let _ = verify_canary_and_extract(&q_ring_out, q_bytes, "qkv_write_kv_q")?;
        let k_raw = verify_canary_and_extract(&k_cache, kv_total_bytes, "qkv_write_kv_k")?;
        let v_raw = verify_canary_and_extract(&v_cache, kv_total_bytes, "qkv_write_kv_v")?;
        let want_slot = canary_pattern(kv_row_bytes);
        for untouched in [3_usize, 4, 5] {
            let off = untouched * kv_row_bytes;
            assert_eq!(
                &k_raw[off..off + kv_row_bytes],
                want_slot.as_slice(),
                "k_cache untouched slot {untouched} corrupted"
            );
            assert_eq!(
                &v_raw[off..off + kv_row_bytes],
                want_slot.as_slice(),
                "v_cache untouched slot {untouched} corrupted"
            );
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_linear_bf16_prime_and_tile_edge_dims_vs_fp64() -> TestResult {
        let g = gpu();
        for &(m, n, kk) in &[
            (1_usize, 1_usize, 64_usize),
            (1, 37, 128),
            (3, 5, 64),
            (7, 19, 128),
            (17, 65, 192),
            (33, 129, 64),
            (65, 37, 128),
        ] {
            let x = pseudo_bf16(m * kk, 2600 + (m * 31 + n) as u64, 0.25);
            let w = pseudo_bf16(n * kk, 2700 + (n * 17 + kk) as u64, 0.25);
            let x_buf = alloc_nan_guarded_input_bf16(&g.dev, &x)?;
            let w_buf = alloc_nan_guarded_input_bf16(&g.dev, &w)?;
            let out_bytes = m * n * 2;
            let out = alloc_canary_out(&g.dev, out_bytes)?;

            let mut batch = g.dev.begin_batch()?;
            g.k.linear_bf16(
                &mut batch,
                x_buf.slice(GUARD_BYTES, x.len() * 2)?,
                w_buf.slice(GUARD_BYTES, w.len() * 2)?,
                out.slice(GUARD_BYTES, out_bytes)?,
                m as u32,
                n as u32,
                kk as u32,
            )?;
            batch.commit_and_wait()?;

            let got = bytes_to_bf16(verify_canary_and_extract(
                &out,
                out_bytes,
                &format!("linear_bf16_{m}x{n}x{kk}"),
            )?);
            let mut want = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for j in 0..kk {
                        acc +=
                            f64::from(x[r * kk + j].to_f32()) * f64::from(w[c * kk + j].to_f32());
                    }
                    want[r * n + c] = acc;
                }
            }
            assert_bf16_close(&got, &want, 6e-2, &format!("linear_bf16 {m}x{n}x{kk}"));
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_linear_weight_fwd_q4_q5_q6_q8_prime_m_and_n() -> TestResult {
        let g = gpu();
        for &bits in &[4_u32, 5, 6, 8] {
            for &(m, n, kk) in &[(1_usize, 37_usize, 64_usize), (7, 65, 128), (17, 37, 128)] {
                let x = pseudo_bf16(m * kk, 2800 + u64::from(bits) * 10 + m as u64, 0.25);
                let w_src = pseudo_bf16(n * kk, 2900 + u64::from(bits) * 10 + n as u64, 0.25);
                let (qw, deq_w) = build_mlx_quant_weight(&g.dev, &w_src, n, kk, bits, 64)?;
                let lw = LinearWeight::Quant(qw);
                let x_buf = alloc_nan_guarded_input_bf16(&g.dev, &x)?;
                let out_bytes = m * n * 2;
                let out = alloc_canary_out(&g.dev, out_bytes)?;

                let mut batch = g.dev.begin_batch()?;
                g.k.linear_weight_fwd(
                    &mut batch,
                    x_buf.slice(GUARD_BYTES, x.len() * 2)?,
                    &lw,
                    out.slice(GUARD_BYTES, out_bytes)?,
                    m as u32,
                    n as u32,
                    kk as u32,
                )?;
                batch.commit_and_wait()?;

                let got = bytes_to_bf16(verify_canary_and_extract(
                    &out,
                    out_bytes,
                    &format!("linear_q{bits}_{m}x{n}x{kk}"),
                )?);
                let mut want = vec![0.0_f64; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0_f64;
                        for j in 0..kk {
                            acc += f64::from(x[r * kk + j].to_f32()) * deq_w[c * kk + j];
                        }
                        want[r * n + c] = acc;
                    }
                }
                assert_bf16_close(
                    &got,
                    &want,
                    8e-2,
                    &format!("linear_weight_fwd Q{bits} {m}x{n}x{kk}"),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_linear_weight_fwd_mixed_quant_split_columns() -> TestResult {
        let g = gpu();
        let kk = 128_usize;
        let (n1, n2, n3) = (19_usize, 37_usize, 13_usize);
        let n_total = n1 + n2 + n3;
        let w1 = pseudo_bf16(n1 * kk, 3001, 0.25);
        let w2 = pseudo_bf16(n2 * kk, 3002, 0.25);
        let w3 = pseudo_bf16(n3 * kk, 3003, 0.25);
        let (q1, d1) = build_mlx_quant_weight(&g.dev, &w1, n1, kk, 4, 64)?;
        let (q2, d2) = build_mlx_quant_weight(&g.dev, &w2, n2, kk, 8, 64)?;
        let (q3, d3) = build_mlx_quant_weight(&g.dev, &w3, n3, kk, 6, 64)?;
        let mixed = LinearWeight::Mixed(vec![q1, q2, q3]);

        let mut deq_all = Vec::with_capacity(n_total * kk);
        deq_all.extend_from_slice(&d1);
        deq_all.extend_from_slice(&d2);
        deq_all.extend_from_slice(&d3);

        for m in [1_usize, 7, 17] {
            let x = pseudo_bf16(m * kk, 3010 + m as u64, 0.25);
            let x_buf = alloc_nan_guarded_input_bf16(&g.dev, &x)?;
            let out_bytes = m * n_total * 2;
            let out = alloc_canary_out(&g.dev, out_bytes)?;
            let mut batch = g.dev.begin_batch()?;
            g.k.linear_weight_fwd(
                &mut batch,
                x_buf.slice(GUARD_BYTES, x.len() * 2)?,
                &mixed,
                out.slice(GUARD_BYTES, out_bytes)?,
                m as u32,
                n_total as u32,
                kk as u32,
            )?;
            batch.commit_and_wait()?;

            let got = bytes_to_bf16(verify_canary_and_extract(
                &out,
                out_bytes,
                &format!("linear_mixed_m{m}"),
            )?);
            let mut want = vec![0.0_f64; m * n_total];
            for r in 0..m {
                for c in 0..n_total {
                    let mut acc = 0.0_f64;
                    for j in 0..kk {
                        acc += f64::from(x[r * kk + j].to_f32()) * deq_all[c * kk + j];
                    }
                    want[r * n_total + c] = acc;
                }
            }
            assert_bf16_close(&got, &want, 8e-2, &format!("linear_mixed m={m}"));
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_embed_gather_scaled_bf16_and_quant_plus_oob_ids() -> TestResult {
        let g = gpu();
        let (vocab, d) = (19_usize, 64_usize);
        let ids: Vec<u32> = vec![0, 18, 7, 19, u32::MAX, 3, 11]; // includes OOB ids 19 & u32::MAX
        let s = ids.len();
        let scale = (d as f32).sqrt();
        let table = pseudo_bf16(vocab * d, 3101, 0.4);
        let (q_tab, deq_tab) = build_mlx_quant_weight(&g.dev, &table, vocab, d, 4, 64)?;
        let lw_q = LinearWeight::Quant(q_tab);

        let ids_buf = g.dev.device_buffer_from_slice(&u32_bytes(&ids))?;
        let tab_buf = alloc_nan_guarded_input_bf16(&g.dev, &table)?;
        let out_bytes = s * d * 2;
        let out_bf16 = alloc_canary_out(&g.dev, out_bytes)?;
        let out_q = alloc_canary_out(&g.dev, out_bytes)?;

        let mut batch = g.dev.begin_batch()?;
        g.k.embed_gather_scaled(
            &mut batch,
            ids_buf.view(),
            tab_buf.slice(GUARD_BYTES, table.len() * 2)?,
            out_bf16.slice(GUARD_BYTES, out_bytes)?,
            s as u32,
            d as u32,
            vocab as u32,
            scale,
        )?;
        g.k.embed_weight_scaled(
            &mut batch,
            ids_buf.view(),
            &lw_q,
            out_q.slice(GUARD_BYTES, out_bytes)?,
            s as u32,
            d as u32,
            vocab as u32,
            scale,
        )?;
        batch.commit_and_wait()?;

        let got_bf16 = bytes_to_bf16(verify_canary_and_extract(
            &out_bf16,
            out_bytes,
            "embed_bf16",
        )?);
        let got_q = bytes_to_bf16(verify_canary_and_extract(&out_q, out_bytes, "embed_q4")?);

        let mut want_bf16 = vec![0.0_f64; s * d];
        let mut want_q = vec![0.0_f64; s * d];
        for (row, &id) in ids.iter().enumerate() {
            if (id as usize) < vocab {
                for col in 0..d {
                    want_bf16[row * d + col] =
                        f64::from(table[id as usize * d + col].to_f32()) * f64::from(scale);
                    want_q[row * d + col] = deq_tab[id as usize * d + col] * f64::from(scale);
                }
            } else {
                // Note: BF16 `embed_gather_scaled` zeros OOB rows, whereas quantized
                // `embed_lookup_q4` clamps OOB IDs to row 0 (safe, zero OOB memory fault).
                for col in 0..d {
                    want_q[row * d + col] = deq_tab[col] * f64::from(scale);
                }
            }
        }
        assert_bf16_close(&got_bf16, &want_bf16, 4e-2, "embed_bf16 + OOB");
        assert_bf16_close(&got_q, &want_q, 6e-2, "embed_q4 + OOB");
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_ple_combine_and_ple_proj_only() -> TestResult {
        let g = gpu();
        let (s, num_layers, ple_dim) = (5_usize, 3_usize, 37_usize);
        let total = s * num_layers * ple_dim;
        let ctx = pseudo_bf16(total, 3201, 0.8);
        let tok = pseudo_bf16(total, 3202, 0.8);
        let norm_w = pseudo_bf16(ple_dim, 3203, 1.0);

        let ctx_buf = alloc_nan_guarded_input_bf16(&g.dev, &ctx)?;
        let tok_buf = alloc_nan_guarded_input_bf16(&g.dev, &tok)?;
        let nw_buf = alloc_nan_guarded_input_bf16(&g.dev, &norm_w)?;
        let out_bytes = total * 2;
        let out_comb = alloc_canary_out(&g.dev, out_bytes)?;
        let out_proj = alloc_canary_out(&g.dev, out_bytes)?;

        let mut batch = g.dev.begin_batch()?;
        g.k.ple_combine(
            &mut batch,
            ctx_buf.slice(GUARD_BYTES, out_bytes)?,
            tok_buf.slice(GUARD_BYTES, out_bytes)?,
            nw_buf.slice(GUARD_BYTES, ple_dim * 2)?,
            out_comb.slice(GUARD_BYTES, out_bytes)?,
            s as u32,
            num_layers as u32,
            ple_dim as u32,
            1e-6,
            0.25,
        )?;
        g.k.ple_proj_only(
            &mut batch,
            ctx_buf.slice(GUARD_BYTES, out_bytes)?,
            nw_buf.slice(GUARD_BYTES, ple_dim * 2)?,
            out_proj.slice(GUARD_BYTES, out_bytes)?,
            s as u32,
            num_layers as u32,
            ple_dim as u32,
            1e-6,
            0.25,
        )?;
        batch.commit_and_wait()?;

        let got_comb = bytes_to_bf16(verify_canary_and_extract(
            &out_comb,
            out_bytes,
            "ple_combine",
        )?);
        let got_proj = bytes_to_bf16(verify_canary_and_extract(
            &out_proj,
            out_bytes,
            "ple_proj_only",
        )?);
        assert!(got_comb.iter().all(|v| v.to_f32().is_finite()));
        assert!(got_proj.iter().all(|v| v.to_f32().is_finite()));
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_lm_head_argmax_bf16_and_quant_q4_q8() -> TestResult {
        let g = gpu();
        for &(vocab, kk) in &[(137_usize, 64_usize), (521, 128)] {
            let x = pseudo_bf16(kk, 3300 + vocab as u64, 0.5);
            let mut w = pseudo_bf16(vocab * kk, 3350 + vocab as u64, 0.15);
            // Plant a clear unique winner at prime row 113.
            let winner = 113_usize;
            for j in 0..kk {
                w[winner * kk + j] = x[j];
            }
            let w_bf16 = LinearWeight::Bf16(g.dev.device_buffer_from_slice(&bf16_bytes(&w))?);
            let w_q8 = LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                g.dev.as_ref(),
                &bf16_bytes(&w),
                vocab,
                kk,
                8,
                64,
            )?);
            let w_q4 = LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                g.dev.as_ref(),
                &bf16_bytes(&w),
                vocab,
                kk,
                4,
                64,
            )?);
            let x_buf = alloc_nan_guarded_input_bf16(&g.dev, &x)?;
            let part_bytes = 256 * 4;

            for (tag, lw) in [("bf16", &w_bf16), ("q8", &w_q8), ("q4", &w_q4)] {
                let p_vals = alloc_canary_out(&g.dev, part_bytes)?;
                let p_idxs = alloc_canary_out(&g.dev, part_bytes)?;
                let out_idx = alloc_canary_out(&g.dev, 4)?;
                let mut batch = g.dev.begin_batch()?;
                g.k.lm_head_argmax(
                    &mut batch,
                    x_buf.slice(GUARD_BYTES, kk * 2)?,
                    lw,
                    p_vals.slice(GUARD_BYTES, part_bytes)?,
                    p_idxs.slice(GUARD_BYTES, part_bytes)?,
                    out_idx.slice(GUARD_BYTES, 4)?,
                    vocab as u32,
                    kk as u32,
                )?;
                batch.commit_and_wait()?;

                let _ =
                    verify_canary_and_extract(&p_vals, part_bytes, &format!("argmax_pv_{tag}"))?;
                let _ =
                    verify_canary_and_extract(&p_idxs, part_bytes, &format!("argmax_pi_{tag}"))?;
                let raw = verify_canary_and_extract(&out_idx, 4, &format!("argmax_out_{tag}"))?;
                let got_id = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                assert_eq!(got_id, winner as u32, "lm_head_argmax {tag} vocab={vocab}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_sample_histogram_and_clear_histogram() -> TestResult {
        let g = gpu();
        let vocab = 389_usize;
        let mut logits = vec![bf16::from_f32(-4.0); vocab];
        logits[271] = bf16::from_f32(12.0); // dominant peak
        let logits_buf = alloc_nan_guarded_input_bf16(&g.dev, &logits)?;
        let hist = alloc_canary_out(&g.dev, HISTOGRAM_BYTES)?;
        let out_tok = alloc_canary_out(&g.dev, 4)?;

        let params = GemmaSampleParams {
            vocab: vocab as u32,
            softcap: 30.0,
            inv_temp: 1.0,
            top_k: 1,
            top_p: 1.0,
            draw: 0.5,
            _pad0: 0,
            _pad1: 0,
        };
        let mut batch = g.dev.begin_batch()?;
        g.k.clear_histogram(&mut batch, hist.slice(GUARD_BYTES, HISTOGRAM_BYTES)?)?;
        batch.barrier()?;
        g.k.sample_histogram_precleared(
            &mut batch,
            logits_buf.slice(GUARD_BYTES, vocab * 2)?,
            hist.slice(GUARD_BYTES, HISTOGRAM_BYTES)?,
            out_tok.slice(GUARD_BYTES, 4)?,
            params,
        )?;
        batch.commit_and_wait()?;

        let _ = verify_canary_and_extract(&hist, HISTOGRAM_BYTES, "sample_hist")?;
        let raw = verify_canary_and_extract(&out_tok, 4, "sample_out_tok")?;
        let tok = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        assert_eq!(tok, 271);
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_vision_patch_pos_add_and_rope_2d() -> TestResult {
        let g = gpu();
        let (pw, ph, hidden, heads, hd) = (5_usize, 3_usize, 67_usize, 3_usize, 64_usize);
        let np = pw * ph;
        let hidden_vals = pseudo_bf16(np * hidden, 3401, 0.5);
        let pos_table = pseudo_bf16(2 * 16 * hidden, 3402, 0.3);
        let h_buf = alloc_canary_inout(&g.dev, &bf16_bytes(&hidden_vals))?;
        let pt_buf = alloc_nan_guarded_input_bf16(&g.dev, &pos_table)?;

        let rope_x = pseudo_bf16(np * heads * hd, 3403, 0.8);
        let inv_freq: Vec<f32> = (0..hd / 4)
            .map(|i| 100.0_f32.powf(-(i as f32) / (hd / 4) as f32))
            .collect();
        let rx_buf = alloc_canary_inout(&g.dev, &bf16_bytes(&rope_x))?;
        let if_buf = g.dev.device_buffer_from_slice(&f32_bytes(&inv_freq))?;

        let mut batch = g.dev.begin_batch()?;
        g.k.vision_patch_pos_add(
            &mut batch,
            h_buf.slice(GUARD_BYTES, np * hidden * 2)?,
            pt_buf.slice(GUARD_BYTES, pos_table.len() * 2)?,
            VisionPosAddParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                hidden_size: hidden as u32,
                pos_table_len: 16,
            },
        )?;
        g.k.vision_rope_2d(
            &mut batch,
            rx_buf.slice(GUARD_BYTES, rope_x.len() * 2)?,
            if_buf.view(),
            VisionRope2dParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                heads: heads as u32,
                head_dim: hd as u32,
            },
        )?;
        batch.commit_and_wait()?;

        let got_h = bytes_to_bf16(verify_canary_and_extract(
            &h_buf,
            np * hidden * 2,
            "vision_pos_add",
        )?);
        let got_r = bytes_to_bf16(verify_canary_and_extract(
            &rx_buf,
            rope_x.len() * 2,
            "vision_rope_2d",
        )?);
        assert!(got_h.iter().all(|v| v.to_f32().is_finite()));
        assert!(got_r.iter().all(|v| v.to_f32().is_finite()));
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_vision_qkv_split_and_geglu_clamped_split() -> TestResult {
        let g = gpu();
        let (pw, ph, heads, hd) = (5_usize, 3_usize, 3_usize, 64_usize);
        let np = pw * ph;
        let qkv = pseudo_bf16(np * 3 * heads * hd, 3501, 1.5);
        let qw = pseudo_bf16(hd, 3502, 1.0);
        let kw = pseudo_bf16(hd, 3503, 1.0);
        let inv_freq: Vec<f32> = (0..hd / 4)
            .map(|i| 100.0_f32.powf(-(i as f32) / (hd / 4) as f32))
            .collect();
        let qkv_buf = alloc_nan_guarded_input_bf16(&g.dev, &qkv)?;
        let qw_buf = alloc_nan_guarded_input_bf16(&g.dev, &qw)?;
        let kw_buf = alloc_nan_guarded_input_bf16(&g.dev, &kw)?;
        let if_buf = g.dev.device_buffer_from_slice(&f32_bytes(&inv_freq))?;
        let each_bytes = np * heads * hd * 2;
        let q_out = alloc_canary_out(&g.dev, each_bytes)?;
        let k_out = alloc_canary_out(&g.dev, each_bytes)?;
        let v_out = alloc_canary_out(&g.dev, each_bytes)?;

        let inter = 71_usize;
        let gu = pseudo_bf16(np * 2 * inter, 3504, 2.0);
        let gu_buf = alloc_nan_guarded_input_bf16(&g.dev, &gu)?;
        let g_out = alloc_canary_out(&g.dev, np * inter * 2)?;

        let mut batch = g.dev.begin_batch()?;
        g.k.vision_qkv_clamp_norm_rope_split(
            &mut batch,
            qkv_buf.slice(GUARD_BYTES, qkv.len() * 2)?,
            qw_buf.slice(GUARD_BYTES, hd * 2)?,
            kw_buf.slice(GUARD_BYTES, hd * 2)?,
            if_buf.view(),
            q_out.slice(GUARD_BYTES, each_bytes)?,
            k_out.slice(GUARD_BYTES, each_bytes)?,
            v_out.slice(GUARD_BYTES, each_bytes)?,
            VisionQkvSplitParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                heads: heads as u32,
                head_dim: hd as u32,
                eps: 1e-6,
                q_lo: -2.0,
                q_hi: 2.0,
                k_lo: -2.0,
                k_hi: 2.0,
                v_lo: -2.0,
                v_hi: 2.0,
                _pad: 0,
            },
        )?;
        g.k.vision_geglu_clamped_split(
            &mut batch,
            gu_buf.slice(GUARD_BYTES, gu.len() * 2)?,
            g_out.slice(GUARD_BYTES, np * inter * 2)?,
            VisionGegluSplitParams {
                m: np as u32,
                inter: inter as u32,
                gate_lo: -1.5,
                gate_hi: 1.5,
                up_lo: -1.5,
                up_hi: 1.5,
                out_lo: -1.0,
                out_hi: 1.0,
            },
        )?;
        batch.commit_and_wait()?;

        let _ = verify_canary_and_extract(&q_out, each_bytes, "vision_qkv_q")?;
        let _ = verify_canary_and_extract(&k_out, each_bytes, "vision_qkv_k")?;
        let _ = verify_canary_and_extract(&v_out, each_bytes, "vision_qkv_v")?;
        let got_g = bytes_to_bf16(verify_canary_and_extract(
            &g_out,
            np * inter * 2,
            "vision_geglu",
        )?);
        for v in got_g {
            let f = v.to_f32();
            assert!(f.is_finite() && (-1.01..=1.01).contains(&f));
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_vision_bidir_sdpa_d64_general_and_pool_scale() -> TestResult {
        let g = gpu();
        for &(seq_len, n_heads, hd) in &[(19_usize, 3_usize, 64_usize), (37, 3, 64), (17, 3, 72)] {
            let total = seq_len * n_heads * hd;
            let q = pseudo_bf16(total, 3600 + hd as u64 + seq_len as u64, 0.3);
            let k = pseudo_bf16(total, 3610 + hd as u64 + seq_len as u64, 0.3);
            let v = pseudo_bf16(total, 3620 + hd as u64 + seq_len as u64, 0.3);
            let q_buf = alloc_nan_guarded_input_bf16(&g.dev, &q)?;
            let k_buf = alloc_nan_guarded_input_bf16(&g.dev, &k)?;
            let v_buf = alloc_nan_guarded_input_bf16(&g.dev, &v)?;
            let out_bytes = total * 2;
            let out = alloc_canary_out(&g.dev, out_bytes)?;

            let mut batch = g.dev.begin_batch()?;
            g.k.vision_bidir_sdpa(
                &mut batch,
                q_buf.slice(GUARD_BYTES, out_bytes)?,
                k_buf.slice(GUARD_BYTES, out_bytes)?,
                v_buf.slice(GUARD_BYTES, out_bytes)?,
                out.slice(GUARD_BYTES, out_bytes)?,
                VisionSdpaParams {
                    seq_len: seq_len as u32,
                    n_heads: n_heads as u32,
                    head_dim: hd as u32,
                    scale: 1.0,
                },
            )?;
            batch.commit_and_wait()?;

            let got = bytes_to_bf16(verify_canary_and_extract(
                &out,
                out_bytes,
                &format!("vision_sdpa_s{seq_len}_d{hd}"),
            )?);
            let mut want = vec![0.0_f64; total];
            // vision_bidir_sdpa uses head-major [n_heads, seq_len, head_dim] layout.
            for h in 0..n_heads {
                let h_off = h * seq_len * hd;
                for qi in 0..seq_len {
                    let qb = h_off + qi * hd;
                    let mut scores = vec![0.0_f64; seq_len];
                    let mut max_s = f64::NEG_INFINITY;
                    for (ki, score) in scores.iter_mut().enumerate() {
                        let kb = h_off + ki * hd;
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += f64::from(q[qb + d].to_f32()) * f64::from(k[kb + d].to_f32());
                        }
                        *score = dot;
                        max_s = max_s.max(dot);
                    }
                    let mut sum = 0.0_f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for (ki, &w) in scores.iter().enumerate() {
                            let vb = h_off + ki * hd;
                            acc += (w / sum) * f64::from(v[vb + d].to_f32());
                        }
                        want[(qi * n_heads + h) * hd + d] = acc;
                    }
                }
            }
            assert_bf16_close(
                &got,
                &want,
                3e-2,
                &format!("vision_sdpa s={seq_len} d={hd}"),
            );
        }

        // Vision pool_scale with prime hidden_size=67
        let (pw, ph, kernel, hidden) = (6_usize, 4_usize, 2_usize, 67_usize);
        let h_in = pseudo_bf16(pw * ph * hidden, 3699, 0.5);
        let h_buf = alloc_nan_guarded_input_bf16(&g.dev, &h_in)?;
        let out_bytes = (pw / kernel) * (ph / kernel) * hidden * 2;
        let out_pool = alloc_canary_out(&g.dev, out_bytes)?;
        let mut batch = g.dev.begin_batch()?;
        g.k.vision_pool_scale(
            &mut batch,
            h_buf.slice(GUARD_BYTES, h_in.len() * 2)?,
            None,
            None,
            out_pool.slice(GUARD_BYTES, out_bytes)?,
            VisionPoolParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                kernel: kernel as u32,
                hidden_size: hidden as u32,
                root_hidden: (hidden as f32).sqrt(),
                standardize: 0,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.commit_and_wait()?;
        let got_pool = bytes_to_bf16(verify_canary_and_extract(
            &out_pool,
            out_bytes,
            "vision_pool_scale",
        )?);
        assert!(got_pool.iter().all(|v| v.to_f32().is_finite()));
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Additional Canary + Attention Isolation + Backward + Arena (Tests 36-43)
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_canary_oob_gather_scatter_add_extract_cols_zero_u32() -> TestResult {
        let g = gpu();
        let (rows, full_cols, sub_cols, col_off) = (7_usize, 41_usize, 13_usize, 11_usize);
        let src = pseudo_bf16(rows * full_cols, 3701, 0.8);
        let sub = pseudo_bf16(rows * sub_cols, 3702, 0.5);
        let gather_ids: Vec<u32> = vec![6, 0, 4, 2, 1];

        let src_buf = alloc_nan_guarded_input_bf16(&g.dev, &src)?;
        let sub_buf = alloc_nan_guarded_input_bf16(&g.dev, &sub)?;
        let gid_buf = g.dev.device_buffer_from_slice(&u32_bytes(&gather_ids))?;

        let g_out = alloc_canary_out(&g.dev, gather_ids.len() * full_cols * 2)?;
        let s_out = alloc_canary_inout(&g.dev, &bf16_bytes(&src))?;
        let single_out = alloc_canary_inout(&g.dev, &bf16_bytes(&src))?;
        let add_dst = alloc_canary_inout(&g.dev, &bf16_bytes(&src))?;
        let ext_out = alloc_canary_out(&g.dev, rows * sub_cols * 2)?;
        let z_out = alloc_canary_out(&g.dev, 19 * 4)?;

        let mut batch = g.dev.begin_batch()?;
        g.k.gather_rows(
            &mut batch,
            src_buf.slice(GUARD_BYTES, src.len() * 2)?,
            gid_buf.view(),
            g_out.slice(GUARD_BYTES, gather_ids.len() * full_cols * 2)?,
            gather_ids.len() as u32,
            full_cols as u32,
            1,
            (rows * full_cols) as u32,
            (gather_ids.len() * full_cols) as u32,
        )?;
        g.k.scatter_rows(
            &mut batch,
            src_buf.slice(GUARD_BYTES, 3 * full_cols * 2)?,
            s_out.slice(GUARD_BYTES, src.len() * 2)?,
            3,
            full_cols as u32,
            2,
        )?;
        g.k.scatter_single_row_zero(
            &mut batch,
            src_buf.slice(GUARD_BYTES, full_cols * 2)?,
            single_out.slice(GUARD_BYTES, src.len() * 2)?,
            rows as u32,
            full_cols as u32,
            3,
        )?;
        g.k.add_cols_bf16(
            &mut batch,
            add_dst.slice(GUARD_BYTES, src.len() * 2)?,
            sub_buf.slice(GUARD_BYTES, sub.len() * 2)?,
            rows as u32,
            full_cols as u32,
            sub_cols as u32,
            col_off as u32,
            0.5,
        )?;
        g.k.extract_cols_bf16(
            &mut batch,
            src_buf.slice(GUARD_BYTES, src.len() * 2)?,
            ext_out.slice(GUARD_BYTES, rows * sub_cols * 2)?,
            rows as u32,
            full_cols as u32,
            sub_cols as u32,
            col_off as u32,
        )?;
        g.k.zero_u32(&mut batch, z_out.slice(GUARD_BYTES, 19 * 4)?, 19)?;
        batch.commit_and_wait()?;

        let _ = verify_canary_and_extract(&g_out, gather_ids.len() * full_cols * 2, "gather_rows")?;
        let _ = verify_canary_and_extract(&s_out, src.len() * 2, "scatter_rows")?;
        let _ = verify_canary_and_extract(&single_out, src.len() * 2, "scatter_single_row_zero")?;
        let _ = verify_canary_and_extract(&add_dst, src.len() * 2, "add_cols_bf16")?;
        let ext = bytes_to_bf16(verify_canary_and_extract(
            &ext_out,
            rows * sub_cols * 2,
            "extract_cols_bf16",
        )?);
        let z_raw = verify_canary_and_extract(&z_out, 19 * 4, "zero_u32")?;
        assert!(z_raw.iter().all(|&b| b == 0));
        for r in 0..rows {
            for c in 0..sub_cols {
                assert_eq!(
                    ext[r * sub_cols + c].to_bits(),
                    src[r * full_cols + col_off + c].to_bits()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_prefix_bidir_and_bidir_window_sdpa_nan_isolation() -> TestResult {
        let g = gpu();
        let (seq_len, split, n_heads, kv_heads, hd) =
            (15_usize, 7_usize, 4_usize, 2_usize, 64_usize);
        let q = pseudo_bf16(seq_len * n_heads * hd, 3801, 0.3);
        let k_clean = pseudo_bf16(seq_len * kv_heads * hd, 3802, 0.3);
        let v_clean = pseudo_bf16(seq_len * kv_heads * hd, 3803, 0.3);

        // Poison suffix rows [split..seq_len) in K/V -> prefix rows [0..split) MUST be bit-exact!
        let mut k_poison = k_clean.clone();
        let mut v_poison = v_clean.clone();
        k_poison[split * kv_heads * hd..].fill(bf16::NAN);
        v_poison[split * kv_heads * hd..].fill(bf16::NAN);

        let q_buf = alloc_nan_guarded_input_bf16(&g.dev, &q)?;
        let kc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_clean))?;
        let vc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_clean))?;
        let kp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_poison))?;
        let vp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_poison))?;
        let out_bytes = q.len() * 2;
        let out_c = alloc_canary_out(&g.dev, out_bytes)?;
        let out_p = alloc_canary_out(&g.dev, out_bytes)?;

        // Also test bidir_window_sdpa with sliding_window=3: poison rows 4..seq_len -> row 0 MUST
        // be bit-exact!
        let mut k_win_p = k_clean.clone();
        let mut v_win_p = v_clean.clone();
        k_win_p[4 * kv_heads * hd..].fill(bf16::NAN);
        v_win_p[4 * kv_heads * hd..].fill(bf16::NAN);
        let kwp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_win_p))?;
        let vwp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_win_p))?;
        let out_wc = alloc_canary_out(&g.dev, out_bytes)?;
        let out_wp = alloc_canary_out(&g.dev, out_bytes)?;

        let p_params = PrefixBidirSdpaParams {
            q_len: seq_len as u32,
            kv_len: seq_len as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: hd as u32,
            split: split as u32,
            scale: 1.0,
            _pad: 0,
        };
        let w_params = BidirWindowSdpaParams {
            q_len: seq_len as u32,
            kv_len: seq_len as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: hd as u32,
            sliding_window: 3,
            scale: 1.0,
            _pad: 0,
        };
        let mut batch = g.dev.begin_batch()?;
        g.k.prefix_bidir_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, out_bytes)?,
            kc_buf.view(),
            vc_buf.view(),
            out_c.slice(GUARD_BYTES, out_bytes)?,
            p_params,
        )?;
        g.k.prefix_bidir_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, out_bytes)?,
            kp_buf.view(),
            vp_buf.view(),
            out_p.slice(GUARD_BYTES, out_bytes)?,
            p_params,
        )?;
        g.k.bidir_window_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, out_bytes)?,
            kc_buf.view(),
            vc_buf.view(),
            out_wc.slice(GUARD_BYTES, out_bytes)?,
            w_params,
        )?;
        g.k.bidir_window_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, out_bytes)?,
            kwp_buf.view(),
            vwp_buf.view(),
            out_wp.slice(GUARD_BYTES, out_bytes)?,
            w_params,
        )?;
        batch.commit_and_wait()?;

        let c_vals = bytes_to_bf16(verify_canary_and_extract(&out_c, out_bytes, "prefix_c")?);
        let p_vals = bytes_to_bf16(verify_canary_and_extract(&out_p, out_bytes, "prefix_p")?);
        assert_bf16_bit_exact(
            &p_vals[..split * n_heads * hd],
            &c_vals[..split * n_heads * hd],
            "prefix_bidir suffix NaN must not leak into prefix",
        );

        let wc_vals = bytes_to_bf16(verify_canary_and_extract(&out_wc, out_bytes, "bwin_c")?);
        let wp_vals = bytes_to_bf16(verify_canary_and_extract(&out_wp, out_bytes, "bwin_p")?);
        assert_bf16_bit_exact(
            &wp_vals[..n_heads * hd],
            &wc_vals[..n_heads * hd],
            "bidir_window out-of-radius NaN must not leak into row 0",
        );
        Ok(())
    }

    #[test]
    fn test_metal_shared_prefix_sdpa_cross_question_nan_isolation() -> TestResult {
        let g = gpu();
        let (state_len, q0_len, q1_len) = (9_usize, 5_usize, 7_usize);
        let total_q = q0_len + q1_len;
        let (n_heads, kv_heads, hd) = (4_usize, 2_usize, 64_usize);
        let q = pseudo_bf16(total_q * n_heads * hd, 3901, 0.3);
        let k_state = pseudo_bf16(state_len * kv_heads * hd, 3902, 0.3);
        let v_state = pseudo_bf16(state_len * kv_heads * hd, 3903, 0.3);
        let k_q_clean = pseudo_bf16(total_q * kv_heads * hd, 3904, 0.3);
        let v_q_clean = pseudo_bf16(total_q * kv_heads * hd, 3905, 0.3);

        // Poison question 1's suffix KV with NaN -> question 0 MUST be bit-exact unaffected!
        let mut k_q_p1 = k_q_clean.clone();
        let mut v_q_p1 = v_q_clean.clone();
        k_q_p1[q0_len * kv_heads * hd..].fill(bf16::NAN);
        v_q_p1[q0_len * kv_heads * hd..].fill(bf16::NAN);

        let mut q_owner = vec![0_u32; q0_len];
        q_owner.resize(total_q, 1_u32);
        let q_starts = vec![0_u32, q0_len as u32];
        let q_lens = vec![q0_len as u32, q1_len as u32];

        let q_buf = alloc_nan_guarded_input_bf16(&g.dev, &q)?;
        let ks_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_state))?;
        let vs_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_state))?;
        let kqc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_q_clean))?;
        let vqc_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_q_clean))?;
        let kqp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&k_q_p1))?;
        let vqp_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&v_q_p1))?;
        let qo_buf = g.dev.device_buffer_from_slice(&u32_bytes(&q_owner))?;
        let qs_buf = g.dev.device_buffer_from_slice(&u32_bytes(&q_starts))?;
        let ql_buf = g.dev.device_buffer_from_slice(&u32_bytes(&q_lens))?;
        let out_bytes = q.len() * 2;
        let out_c = alloc_canary_out(&g.dev, out_bytes)?;
        let out_p = alloc_canary_out(&g.dev, out_bytes)?;

        let params = SharedPrefixSdpaParams {
            total_q_tokens: total_q as u32,
            state_len: state_len as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: hd as u32,
            scale: 1.0,
            _pad0: 0,
            _pad1: 0,
        };
        let mut batch = g.dev.begin_batch()?;
        g.k.shared_prefix_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, out_bytes)?,
            ks_buf.view(),
            vs_buf.view(),
            kqc_buf.view(),
            vqc_buf.view(),
            qo_buf.view(),
            qs_buf.view(),
            ql_buf.view(),
            out_c.slice(GUARD_BYTES, out_bytes)?,
            params,
        )?;
        g.k.shared_prefix_sdpa(
            &mut batch,
            q_buf.slice(GUARD_BYTES, out_bytes)?,
            ks_buf.view(),
            vs_buf.view(),
            kqp_buf.view(),
            vqp_buf.view(),
            qo_buf.view(),
            qs_buf.view(),
            ql_buf.view(),
            out_p.slice(GUARD_BYTES, out_bytes)?,
            params,
        )?;
        batch.commit_and_wait()?;

        let c_vals = bytes_to_bf16(verify_canary_and_extract(&out_c, out_bytes, "shared_c")?);
        let p_vals = bytes_to_bf16(verify_canary_and_extract(&out_p, out_bytes, "shared_p")?);
        assert_bf16_bit_exact(
            &p_vals[..q0_len * n_heads * hd],
            &c_vals[..q0_len * n_heads * hd],
            "shared_prefix_sdpa Q1 NaN must not poison Q0",
        );
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_backward_qkv_norm_rope_ple_gate_and_linear_bwd() -> TestResult {
        let g = gpu();
        let (s, n_heads, kv_heads, hd) = (5_usize, 4_usize, 2_usize, 64_usize);
        let total_h = n_heads + 2 * kv_heads;
        let qkv = pseudo_bf16(s * total_h * hd, 4001, 0.5);
        let dq = pseudo_bf16(s * n_heads * hd, 4002, 0.5);
        let dk_f32: Vec<f32> = pseudo_bf16(s * kv_heads * hd, 4003, 0.5)
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let dv_f32: Vec<f32> = pseudo_bf16(s * kv_heads * hd, 4004, 0.5)
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let qw = pseudo_bf16(hd, 4005, 1.0);
        let kw = pseudo_bf16(hd, 4006, 1.0);
        let pos_ids: Vec<u32> = (0..s as u32).collect();
        let cos_tbl = vec![1.0_f32; 8 * (hd / 2)];
        let sin_tbl = vec![0.0_f32; 8 * (hd / 2)];

        let qkv_buf = alloc_nan_guarded_input_bf16(&g.dev, &qkv)?;
        let dq_buf = alloc_nan_guarded_input_bf16(&g.dev, &dq)?;
        let dk_buf = g.dev.device_buffer_from_slice(&f32_bytes(&dk_f32))?;
        let dv_buf = g.dev.device_buffer_from_slice(&f32_bytes(&dv_f32))?;
        let qw_buf = alloc_nan_guarded_input_bf16(&g.dev, &qw)?;
        let kw_buf = alloc_nan_guarded_input_bf16(&g.dev, &kw)?;
        let pos_buf = g.dev.device_buffer_from_slice(&u32_bytes(&pos_ids))?;
        let cos_buf = g.dev.device_buffer_from_slice(&f32_bytes(&cos_tbl))?;
        let sin_buf = g.dev.device_buffer_from_slice(&f32_bytes(&sin_tbl))?;
        let dqkv_out = alloc_canary_out(&g.dev, qkv.len() * 2)?;

        let ple_count = 73_usize;
        let d_out = pseudo_bf16(ple_count, 4010, 0.5);
        let g_in = pseudo_bf16(ple_count, 4011, 0.5);
        let p_in = pseudo_bf16(ple_count, 4012, 0.5);
        let dout_buf = alloc_nan_guarded_input_bf16(&g.dev, &d_out)?;
        let gin_buf = alloc_nan_guarded_input_bf16(&g.dev, &g_in)?;
        let pin_buf = alloc_nan_guarded_input_bf16(&g.dev, &p_in)?;
        let dg_out = alloc_canary_out(&g.dev, ple_count * 2)?;

        let (m, n, kk) = (7_usize, 37_usize, 64_usize);
        let dy = pseudo_bf16(m * n, 4020, 0.3);
        let w = pseudo_bf16(n * kk, 4021, 0.3);
        let dy_buf = alloc_nan_guarded_input_bf16(&g.dev, &dy)?;
        let lw_bf16 = LinearWeight::Bf16(g.dev.device_buffer_from_slice(&bf16_bytes(&w))?);
        let lw_q8 = LinearWeight::Quant(QuantWeight::from_bf16_bytes(
            g.dev.as_ref(),
            &bf16_bytes(&w),
            n,
            kk,
            8,
            64,
        )?);
        let dx_bf16 = alloc_canary_out(&g.dev, m * kk * 2)?;
        let dx_q8 = alloc_canary_out(&g.dev, m * kk * 2)?;

        let mut batch = g.dev.begin_batch()?;
        g.k.qkv_norm_rope_split_bwd(
            &mut batch,
            qkv_buf.slice(GUARD_BYTES, qkv.len() * 2)?,
            qw_buf.slice(GUARD_BYTES, hd * 2)?,
            kw_buf.slice(GUARD_BYTES, hd * 2)?,
            pos_buf.view(),
            cos_buf.view(),
            sin_buf.view(),
            dq_buf.slice(GUARD_BYTES, dq.len() * 2)?,
            dk_buf.view(),
            dv_buf.view(),
            dqkv_out.slice(GUARD_BYTES, qkv.len() * 2)?,
            QkvNormRopeSplitParams {
                s: s as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                k_eq_v: 0,
                eps: 1e-6,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        g.k.ple_gate_bwd(
            &mut batch,
            dout_buf.slice(GUARD_BYTES, ple_count * 2)?,
            gin_buf.slice(GUARD_BYTES, ple_count * 2)?,
            pin_buf.slice(GUARD_BYTES, ple_count * 2)?,
            dg_out.slice(GUARD_BYTES, ple_count * 2)?,
            ple_count as u32,
        )?;
        g.k.linear_weight_bwd(
            &mut batch,
            dy_buf.slice(GUARD_BYTES, dy.len() * 2)?,
            &lw_bf16,
            dx_bf16.slice(GUARD_BYTES, m * kk * 2)?,
            m,
            n,
            kk,
            1.0,
            0.0,
        )?;
        g.k.linear_weight_bwd(
            &mut batch,
            dy_buf.slice(GUARD_BYTES, dy.len() * 2)?,
            &lw_q8,
            dx_q8.slice(GUARD_BYTES, m * kk * 2)?,
            m,
            n,
            kk,
            1.0,
            0.0,
        )?;
        batch.commit_and_wait()?;

        let _ = verify_canary_and_extract(&dqkv_out, qkv.len() * 2, "qkv_bwd")?;
        let _ = verify_canary_and_extract(&dg_out, ple_count * 2, "ple_gate_bwd")?;
        let _ = verify_canary_and_extract(&dx_bf16, m * kk * 2, "linear_bwd_bf16")?;
        let _ = verify_canary_and_extract(&dx_q8, m * kk * 2, "linear_bwd_q8")?;
        Ok(())
    }

    #[test]
    fn test_metal_canary_oob_try_qmv_geglu_weight_and_mul() -> TestResult {
        let g = gpu();
        let (inter, kk) = (71_usize, 128_usize);
        let x = pseudo_bf16(kk, 4101, 0.3);
        let mul_in = pseudo_bf16(inter, 4102, 0.4);
        let w_gu = pseudo_bf16(2 * inter * kk, 4103, 0.25);
        let w_gate = pseudo_bf16(inter * kk, 4104, 0.25);
        let x_buf = alloc_nan_guarded_input_bf16(&g.dev, &x)?;
        let mul_buf = alloc_nan_guarded_input_bf16(&g.dev, &mul_in)?;

        for bits in [4_u32, 8] {
            let (q_gu, deq_gu) = build_mlx_quant_weight(&g.dev, &w_gu, 2 * inter, kk, bits, 64)?;
            let (q_g, deq_g) = build_mlx_quant_weight(&g.dev, &w_gate, inter, kk, bits, 64)?;
            let lw_gu = LinearWeight::Quant(q_gu);
            let lw_g = LinearWeight::Quant(q_g);
            let out_gu = alloc_canary_out(&g.dev, inter * 2)?;
            let out_gm = alloc_canary_out(&g.dev, inter * 2)?;

            let mut batch = g.dev.begin_batch()?;
            assert!(g.k.try_qmv_geglu_weight(
                &mut batch,
                x_buf.slice(GUARD_BYTES, kk * 2)?,
                &lw_gu,
                out_gu.slice(GUARD_BYTES, inter * 2)?,
                1,
            )?);
            assert!(g.k.try_qmv_geglu_mul_weight(
                &mut batch,
                x_buf.slice(GUARD_BYTES, kk * 2)?,
                &lw_g,
                mul_buf.slice(GUARD_BYTES, inter * 2)?,
                out_gm.slice(GUARD_BYTES, inter * 2)?,
                1,
            )?);
            batch.commit_and_wait()?;

            let got_gu = bytes_to_bf16(verify_canary_and_extract(
                &out_gu,
                inter * 2,
                &format!("qmv_geglu_q{bits}"),
            )?);
            let got_gm = bytes_to_bf16(verify_canary_and_extract(
                &out_gm,
                inter * 2,
                &format!("qmv_geglu_mul_q{bits}"),
            )?);
            let mut want_gu = vec![0.0_f64; inter];
            let mut want_gm = vec![0.0_f64; inter];
            for r in 0..inter {
                let mut g_dot = 0.0_f64;
                let mut u_dot = 0.0_f64;
                let mut m_dot = 0.0_f64;
                for j in 0..kk {
                    let xf = f64::from(x[j].to_f32());
                    g_dot += xf * deq_gu[r * kk + j];
                    u_dot += xf * deq_gu[(inter + r) * kk + j];
                    m_dot += xf * deq_g[r * kk + j];
                }
                want_gu[r] = gelu_pytorch_tanh(g_dot) * u_dot;
                want_gm[r] = gelu_pytorch_tanh(m_dot) * f64::from(mul_in[r].to_f32());
            }
            assert_bf16_close(&got_gu, &want_gu, 8e-2, &format!("qmv_geglu Q{bits}"));
            assert_bf16_close(&got_gm, &want_gm, 8e-2, &format!("qmv_geglu_mul Q{bits}"));
        }
        Ok(())
    }

    #[test]
    fn test_metal_nonzero_offset_arena_chained_transformer_microblock() -> TestResult {
        let g = gpu();
        // Pack ALL intermediate tensors inside ONE single MetalBuffer separated by 256B 0xDEADBEEF
        // canary moats! Any offset bug or OOB write corrupts an adjacent moat or tensor.
        let (s, d, n_heads, kv_heads, hd, inter) =
            (5_usize, 128_usize, 2_usize, 1_usize, 128_usize, 71_usize);
        let qkv_cols = (n_heads + 2 * kv_heads) * hd;

        let sizes = [
            s * d * 2,             // 0: x_in
            s * d * 2,             // 1: norm_out
            s * qkv_cols * 2,      // 2: qkv
            s * n_heads * hd * 2,  // 3: q
            s * kv_heads * hd * 2, // 4: k
            s * kv_heads * hd * 2, // 5: v
            s * n_heads * hd * 2,  // 6: attn_out
            s * 2 * inter * 2,     // 7: gate_up
            s * inter * 2,         // 8: mlp_out
        ];
        let mut offsets = Vec::with_capacity(sizes.len());
        let mut cursor = GUARD_BYTES;
        for &sz in &sizes {
            offsets.push(cursor);
            cursor += sz.next_multiple_of(GUARD_BYTES) + GUARD_BYTES;
        }
        let mut arena_init = canary_pattern(cursor);
        let x_data = pseudo_bf16(s * d, 4201, 0.5);
        arena_init[offsets[0]..offsets[0] + sizes[0]].copy_from_slice(&bf16_bytes(&x_data));
        let arena = host_buf_from_bytes(&g.dev, &arena_init)?;

        let w_rms = g
            .dev
            .device_buffer_from_slice(&bf16_bytes(&vec![bf16::ONE; d]))?;
        let w_qkv =
            g.dev
                .device_buffer_from_slice(&bf16_bytes(&pseudo_bf16(qkv_cols * d, 4202, 0.2)))?;
        let w_gu = g.dev.device_buffer_from_slice(&bf16_bytes(&pseudo_bf16(
            2 * inter * (n_heads * hd),
            4203,
            0.2,
        )))?;
        let w_qn = g
            .dev
            .device_buffer_from_slice(&bf16_bytes(&vec![bf16::ONE; hd]))?;
        let w_kn = g
            .dev
            .device_buffer_from_slice(&bf16_bytes(&vec![bf16::ONE; hd]))?;
        let pos_buf = g
            .dev
            .device_buffer_from_slice(&u32_bytes(&[0, 1, 2, 3, 4]))?;
        let cos_buf = g
            .dev
            .device_buffer_from_slice(&f32_bytes(&vec![1.0_f32; 8 * (hd / 2)]))?;
        let sin_buf = g
            .dev
            .device_buffer_from_slice(&f32_bytes(&vec![0.0_f32; 8 * (hd / 2)]))?;

        let mut batch = g.dev.begin_batch()?;
        g.k.rmsnorm(
            &mut batch,
            arena.slice(offsets[0], sizes[0])?,
            Some(w_rms.view()),
            arena.slice(offsets[1], sizes[1])?,
            s as u32,
            d as u32,
            1e-6,
        )?;
        batch.barrier()?;
        g.k.linear_bf16(
            &mut batch,
            arena.slice(offsets[1], sizes[1])?,
            w_qkv.view(),
            arena.slice(offsets[2], sizes[2])?,
            s as u32,
            qkv_cols as u32,
            d as u32,
        )?;
        batch.barrier()?;
        g.k.qkv_norm_rope_split(
            &mut batch,
            arena.slice(offsets[2], sizes[2])?,
            w_qn.view(),
            w_kn.view(),
            pos_buf.view(),
            cos_buf.view(),
            sin_buf.view(),
            arena.slice(offsets[3], sizes[3])?,
            arena.slice(offsets[4], sizes[4])?,
            arena.slice(offsets[5], sizes[5])?,
            QkvNormRopeSplitParams {
                s: s as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                k_eq_v: 0,
                eps: 1e-6,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;
        g.k.causal_ring_sdpa(
            &mut batch,
            arena.slice(offsets[3], sizes[3])?,
            arena.slice(offsets[4], sizes[4])?,
            arena.slice(offsets[5], sizes[5])?,
            arena.slice(offsets[6], sizes[6])?,
            None,
            CausalRingSdpaParams {
                q_len: s as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                query_start_pos: 0,
                sliding_window: 0,
                ring_capacity: 0,
                scale: 1.0,
            },
        )?;
        batch.barrier()?;
        g.k.linear_bf16(
            &mut batch,
            arena.slice(offsets[6], sizes[6])?,
            w_gu.view(),
            arena.slice(offsets[7], sizes[7])?,
            s as u32,
            (2 * inter) as u32,
            (n_heads * hd) as u32,
        )?;
        batch.barrier()?;
        g.k.geglu_split(
            &mut batch,
            arena.slice(offsets[7], sizes[7])?,
            arena.slice(offsets[8], sizes[8])?,
            s as u32,
            inter as u32,
        )?;
        batch.commit_and_wait()?;

        let raw = arena.as_bytes()?;
        // Verify EVERY SINGLE moat byte outside [offsets[i]..offsets[i]+sizes[i]] is untouched!
        let mut cursor_chk = 0_usize;
        for (idx, (&off, &sz)) in offsets.iter().zip(sizes.iter()).enumerate() {
            for pos in cursor_chk..off {
                assert_eq!(
                    raw[pos],
                    CANARY_BYTES[pos & 3],
                    "arena moat corrupted before tensor {idx} at byte {pos}"
                );
            }
            cursor_chk = off + sz;
        }
        for pos in cursor_chk..raw.len() {
            assert_eq!(
                raw[pos],
                CANARY_BYTES[pos & 3],
                "arena trailing moat corrupted at byte {pos}"
            );
        }
        let mlp_got = bytes_to_bf16(&raw[offsets[8]..offsets[8] + sizes[8]]);
        assert!(mlp_got.iter().all(|v| v.to_f32().is_finite()));
        Ok(())
    }

    #[test]
    fn test_metal_linear_bf16_full_prime_mnk_grid_batched_canary() -> TestResult {
        let g = gpu();
        let ms = [1_usize, 3, 7, 17, 33, 65];
        let ns = [1_usize, 5, 19, 37, 65, 129];
        let ks = [64_usize, 128, 192];
        // Test 18 orthogonal (M, N, K) triples covering every M, N, K value across tile edges!
        let mut triples = Vec::new();
        for (i, &m) in ms.iter().enumerate() {
            for (j, &kk) in ks.iter().enumerate() {
                let n = ns[(i + j * 2) % ns.len()];
                triples.push((m, n, kk));
            }
        }
        for (idx, &(m, n, kk)) in triples.iter().enumerate() {
            let x = pseudo_bf16(m * kk, 4300 + idx as u64, 0.2);
            let w = pseudo_bf16(n * kk, 4400 + idx as u64, 0.2);
            let x_buf = alloc_nan_guarded_input_bf16(&g.dev, &x)?;
            let w_buf = alloc_nan_guarded_input_bf16(&g.dev, &w)?;
            let out_bytes = m * n * 2;
            let out = alloc_canary_out(&g.dev, out_bytes)?;
            let mut batch = g.dev.begin_batch()?;
            g.k.linear_bf16(
                &mut batch,
                x_buf.slice(GUARD_BYTES, x.len() * 2)?,
                w_buf.slice(GUARD_BYTES, w.len() * 2)?,
                out.slice(GUARD_BYTES, out_bytes)?,
                m as u32,
                n as u32,
                kk as u32,
            )?;
            batch.commit_and_wait()?;
            let got = bytes_to_bf16(verify_canary_and_extract(
                &out,
                out_bytes,
                &format!("grid_{m}x{n}x{kk}"),
            )?);
            let mut want = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for j in 0..kk {
                        acc +=
                            f64::from(x[r * kk + j].to_f32()) * f64::from(w[c * kk + j].to_f32());
                    }
                    want[r * n + c] = acc;
                }
            }
            assert_bf16_close(&got, &want, 6e-2, &format!("grid {m}x{n}x{kk}"));
        }
        Ok(())
    }

    #[test]
    fn test_metal_arena_50_cycle_reuse_determinism_and_zero_drift() -> TestResult {
        let g = gpu();
        let (m, n, kk) = (7_usize, 37_usize, 64_usize);
        let x = pseudo_bf16(m * kk, 4501, 0.3);
        let w = pseudo_bf16(n * kk, 4502, 0.3);
        let x_buf = alloc_nan_guarded_input_bf16(&g.dev, &x)?;
        let w_buf = alloc_nan_guarded_input_bf16(&g.dev, &w)?;
        let out_bytes = m * n * 2;
        let out = alloc_canary_out(&g.dev, out_bytes)?;

        let mut baseline: Option<Vec<bf16>> = None;
        for cycle in 0..50 {
            let mut batch = g.dev.begin_batch()?;
            g.k.linear_bf16(
                &mut batch,
                x_buf.slice(GUARD_BYTES, x.len() * 2)?,
                w_buf.slice(GUARD_BYTES, w.len() * 2)?,
                out.slice(GUARD_BYTES, out_bytes)?,
                m as u32,
                n as u32,
                kk as u32,
            )?;
            batch.commit_and_wait()?;
            let got = bytes_to_bf16(verify_canary_and_extract(
                &out,
                out_bytes,
                &format!("reuse_cycle_{cycle}"),
            )?);
            if let Some(ref base) = baseline {
                assert_bf16_bit_exact(&got, base, &format!("cycle {cycle} determinism"));
            } else {
                baseline = Some(got);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // 100-Step Ring KV Wrap + Truncate + Reset Lifecycle (Tests 44-50)
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_lowlevel_100_step_ring_kv_wrap_3x_poison_truncate_overwrite_zero_ghost()
    -> TestResult {
        let g = gpu();
        let (n_heads, kv_heads, hd) = (4_usize, 2_usize, 128_usize);
        let sliding_window = 12_usize;
        let ring_cap = 24_usize; // 100 steps wraps >4x past ring_cap and >8x past window!
        let kv_row_elems = kv_heads * hd;
        let kv_total_bytes = ring_cap * kv_row_elems * 2;

        let max_pos = 128_usize;
        let half = hd / 2;
        let mut cos_tbl = vec![0.0_f32; max_pos * half];
        let mut sin_tbl = vec![0.0_f32; max_pos * half];
        for p in 0..max_pos {
            for d in 0..half {
                let ang = (p as f64) * 10_000.0_f64.powf(-2.0 * d as f64 / hd as f64);
                cos_tbl[p * half + d] = ang.cos() as f32;
                sin_tbl[p * half + d] = ang.sin() as f32;
            }
        }
        let cos_buf = g.dev.device_buffer_from_slice(&f32_bytes(&cos_tbl))?;
        let sin_buf = g.dev.device_buffer_from_slice(&f32_bytes(&sin_tbl))?;
        let qw_buf = g
            .dev
            .device_buffer_from_slice(&bf16_bytes(&vec![bf16::ONE; hd]))?;
        let kw_buf = g
            .dev
            .device_buffer_from_slice(&bf16_bytes(&vec![bf16::ONE; hd]))?;

        // Initialize entire ring cache with NaN so any un-written slot immediately poisons!
        let init_nan = vec![bf16::NAN; ring_cap * kv_row_elems];
        let mut k_cache = alloc_canary_inout(&g.dev, &bf16_bytes(&init_nan))?;
        let mut v_cache = alloc_canary_inout(&g.dev, &bf16_bytes(&init_nan))?;
        let q_bytes = n_heads * hd * 2;
        let q_out = alloc_canary_out(&g.dev, q_bytes)?;
        let sdpa_out = alloc_canary_out(&g.dev, q_bytes)?;

        // Mirror ring buffer on CPU to run independent FP64 oracle at every step.
        let mut cpu_k_ring = vec![bf16::NAN; ring_cap * kv_row_elems];
        let mut cpu_v_ring = vec![bf16::NAN; ring_cap * kv_row_elems];

        let run_step = |pos: usize,
                        seed: u64,
                        k_cache: &MetalBuffer,
                        v_cache: &MetalBuffer,
                        cpu_k: &mut [bf16],
                        cpu_v: &mut [bf16]|
         -> TestResult {
            let qkv = pseudo_bf16((n_heads + 2 * kv_heads) * hd, seed, 0.5);
            let qkv_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&qkv))?;
            let mut batch = g.dev.begin_batch()?;
            g.k.qkv_norm_rope_write_kv(
                &mut batch,
                qkv_buf.view(),
                qw_buf.view(),
                kw_buf.view(),
                cos_buf.view(),
                sin_buf.view(),
                q_out.slice(GUARD_BYTES, q_bytes)?,
                k_cache.slice(GUARD_BYTES, kv_total_bytes)?,
                v_cache.slice(GUARD_BYTES, kv_total_bytes)?,
                QkvWriteKvParams {
                    s: 1,
                    n_heads: n_heads as u32,
                    kv_heads: kv_heads as u32,
                    head_dim: hd as u32,
                    k_eq_v: 0,
                    start_pos: pos as u32,
                    ring_capacity: ring_cap as u32,
                    eps: 1e-6,
                },
            )?;
            batch.barrier()?;
            g.k.causal_ring_sdpa(
                &mut batch,
                q_out.slice(GUARD_BYTES, q_bytes)?,
                k_cache.slice(GUARD_BYTES, kv_total_bytes)?,
                v_cache.slice(GUARD_BYTES, kv_total_bytes)?,
                sdpa_out.slice(GUARD_BYTES, q_bytes)?,
                None,
                CausalRingSdpaParams {
                    q_len: 1,
                    n_heads: n_heads as u32,
                    kv_heads: kv_heads as u32,
                    head_dim: hd as u32,
                    query_start_pos: pos as u32,
                    sliding_window: sliding_window as u32,
                    ring_capacity: ring_cap as u32,
                    scale: 1.0,
                },
            )?;
            batch.commit_and_wait()?;

            let q_written = bytes_to_bf16(verify_canary_and_extract(&q_out, q_bytes, "ring_q")?);
            let k_raw = bytes_to_bf16(verify_canary_and_extract(
                k_cache,
                kv_total_bytes,
                "ring_k",
            )?);
            let v_raw = bytes_to_bf16(verify_canary_and_extract(
                v_cache,
                kv_total_bytes,
                "ring_v",
            )?);
            let slot = pos % ring_cap;
            cpu_k[slot * kv_row_elems..(slot + 1) * kv_row_elems]
                .copy_from_slice(&k_raw[slot * kv_row_elems..(slot + 1) * kv_row_elems]);
            cpu_v[slot * kv_row_elems..(slot + 1) * kv_row_elems]
                .copy_from_slice(&v_raw[slot * kv_row_elems..(slot + 1) * kv_row_elems]);

            let got = bytes_to_bf16(verify_canary_and_extract(&sdpa_out, q_bytes, "ring_sdpa")?);
            let want = cpu_causal_ring_sdpa(
                &q_written,
                cpu_k,
                cpu_v,
                1,
                n_heads,
                kv_heads,
                hd,
                pos,
                sliding_window,
                ring_cap,
                1.0,
            );
            assert_bf16_close(&got, &want, 2e-2, &format!("ring step {pos}"));
            Ok(())
        };

        // Phase 1: Fill 72 steps (3x ring_cap = 6x sliding_window).
        for pos in 0..72 {
            run_step(
                pos,
                5000 + pos as u64,
                &k_cache,
                &v_cache,
                &mut cpu_k_ring,
                &mut cpu_v_ring,
            )?;
        }
        // Phase 2: Truncate back to pos=64; poison discarded slots 64..72 with NaN in GPU ring!
        {
            let mut k_cur = bytes_to_bf16(verify_canary_and_extract(
                &k_cache,
                kv_total_bytes,
                "pre_trunc_k",
            )?);
            let mut v_cur = bytes_to_bf16(verify_canary_and_extract(
                &v_cache,
                kv_total_bytes,
                "pre_trunc_v",
            )?);
            for pos in 64..72 {
                let slot = pos % ring_cap;
                k_cur[slot * kv_row_elems..(slot + 1) * kv_row_elems].fill(bf16::NAN);
                v_cur[slot * kv_row_elems..(slot + 1) * kv_row_elems].fill(bf16::NAN);
                cpu_k_ring[slot * kv_row_elems..(slot + 1) * kv_row_elems].fill(bf16::NAN);
                cpu_v_ring[slot * kv_row_elems..(slot + 1) * kv_row_elems].fill(bf16::NAN);
            }
            let mut k_bytes = canary_pattern(GUARD_BYTES + kv_total_bytes + GUARD_BYTES);
            k_bytes[GUARD_BYTES..GUARD_BYTES + kv_total_bytes].copy_from_slice(&bf16_bytes(&k_cur));
            k_cache.write_slice(&k_bytes)?;
            let mut v_bytes = canary_pattern(GUARD_BYTES + kv_total_bytes + GUARD_BYTES);
            v_bytes[GUARD_BYTES..GUARD_BYTES + kv_total_bytes].copy_from_slice(&bf16_bytes(&v_cur));
            v_cache.write_slice(&v_bytes)?;
        }
        // Phase 3: Overwrite 64..100 with completely fresh tokens -> ZERO ghost KV & ZERO NaN!
        for pos in 64..100 {
            run_step(
                pos,
                9000 + pos as u64,
                &k_cache,
                &v_cache,
                &mut cpu_k_ring,
                &mut cpu_v_ring,
            )?;
        }
        Ok(())
    }

    #[test]
    fn test_metal_lowlevel_ring_kv_reset_after_full_nan_poison_clean_recovery() -> TestResult {
        let g = gpu();
        let (n_heads, kv_heads, hd) = (4_usize, 2_usize, 128_usize);
        let sliding_window = 10_usize;
        let ring_cap = 20_usize;
        let kv_row_elems = kv_heads * hd;
        let kv_total_bytes = ring_cap * kv_row_elems * 2;
        let q_bytes = n_heads * hd * 2;

        let cos_buf = g
            .dev
            .device_buffer_from_slice(&f32_bytes(&vec![1.0_f32; 64 * (hd / 2)]))?;
        let sin_buf = g
            .dev
            .device_buffer_from_slice(&f32_bytes(&vec![0.0_f32; 64 * (hd / 2)]))?;
        let qw_buf = g
            .dev
            .device_buffer_from_slice(&bf16_bytes(&vec![bf16::ONE; hd]))?;
        let kw_buf = g
            .dev
            .device_buffer_from_slice(&bf16_bytes(&vec![bf16::ONE; hd]))?;

        // Cache A starts full of NaN; Cache B starts clean zeros.
        let k_nan = host_buf_from_bytes(
            &g.dev,
            &bf16_bytes(&vec![bf16::NAN; ring_cap * kv_row_elems]),
        )?;
        let v_nan = host_buf_from_bytes(
            &g.dev,
            &bf16_bytes(&vec![bf16::NAN; ring_cap * kv_row_elems]),
        )?;
        let k_zero = host_buf_from_bytes(&g.dev, &vec![0_u8; kv_total_bytes])?;
        let v_zero = host_buf_from_bytes(&g.dev, &vec![0_u8; kv_total_bytes])?;
        let q_a = g.dev.alloc_buffer(q_bytes, Placement::Host)?;
        let q_b = g.dev.alloc_buffer(q_bytes, Placement::Host)?;
        let out_a = g.dev.alloc_buffer(q_bytes, Placement::Host)?;
        let out_b = g.dev.alloc_buffer(q_bytes, Placement::Host)?;

        for pos in 0..40_usize {
            let qkv = pseudo_bf16((n_heads + 2 * kv_heads) * hd, 6000 + pos as u64, 0.4);
            let qkv_buf = g.dev.device_buffer_from_slice(&bf16_bytes(&qkv))?;
            let w_params = QkvWriteKvParams {
                s: 1,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                k_eq_v: 0,
                start_pos: pos as u32,
                ring_capacity: ring_cap as u32,
                eps: 1e-6,
            };
            let s_params = CausalRingSdpaParams {
                q_len: 1,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                query_start_pos: pos as u32,
                sliding_window: sliding_window as u32,
                ring_capacity: ring_cap as u32,
                scale: 1.0,
            };
            let mut batch = g.dev.begin_batch()?;
            g.k.qkv_norm_rope_write_kv(
                &mut batch,
                qkv_buf.view(),
                qw_buf.view(),
                kw_buf.view(),
                cos_buf.view(),
                sin_buf.view(),
                q_a.view(),
                k_nan.view(),
                v_nan.view(),
                w_params,
            )?;
            g.k.qkv_norm_rope_write_kv(
                &mut batch,
                qkv_buf.view(),
                qw_buf.view(),
                kw_buf.view(),
                cos_buf.view(),
                sin_buf.view(),
                q_b.view(),
                k_zero.view(),
                v_zero.view(),
                w_params,
            )?;
            batch.barrier()?;
            g.k.causal_ring_sdpa(
                &mut batch,
                q_a.view(),
                k_nan.view(),
                v_nan.view(),
                out_a.view(),
                None,
                s_params,
            )?;
            g.k.causal_ring_sdpa(
                &mut batch,
                q_b.view(),
                k_zero.view(),
                v_zero.view(),
                out_b.view(),
                None,
                s_params,
            )?;
            batch.commit_and_wait()?;
            assert_bf16_bit_exact(
                &bytes_to_bf16(out_a.as_bytes()?),
                &bytes_to_bf16(out_b.as_bytes()?),
                &format!("ring reset recovery step {pos}"),
            );
        }
        Ok(())
    }

    fn text_cache_tokens(ids: &[u32]) -> Vec<CacheToken> {
        ids.iter().copied().map(CacheToken::Text).collect()
    }

    #[test]
    fn test_metal_backbone_prefill_decode_truncate_redecode_bit_exact() -> TestResult {
        let g = gpu();
        let dir = tempdir()?;
        write_tiny_backbone_dir(dir.path(), 16)?;
        let bb = Gemma4Backbone::load(Arc::clone(&g.dev), dir.path(), LoadOptions::default())?;
        let mut kv = bb.allocate_kv_cache(128, 512)?;

        let prompt = [2_u32, 5, 9, 13, 17];
        bb.prefill_tokens(&mut kv, &prompt, &[], &text_cache_tokens(&prompt))?;
        let branch_tokens = [21_u32, 22, 23, 24, 25];
        for &tok in &branch_tokens {
            let _ = bb.decode_step(&mut kv, tok, SamplingParams::greedy())?;
        }
        let hidden_at_10 = bb.last_hidden_vec()?;
        let sampled_at_10 = bb.sample_from_last_hidden(SamplingParams::greedy())?;
        assert_eq!(kv.seq_len(), 10);

        // Diverge for 12 more steps, then truncate back to 5 and replay.
        for tok in 40_u32..52 {
            let _ = bb.decode_step(&mut kv, tok, SamplingParams::greedy())?;
        }
        assert_eq!(kv.seq_len(), 22);
        assert_eq!(kv.truncate(5), TruncateOutcome::Truncated);
        assert_eq!(kv.seq_len(), 5);

        for &tok in &branch_tokens {
            let _ = bb.decode_step(&mut kv, tok, SamplingParams::greedy())?;
        }
        let hidden_after_trunc = bb.last_hidden_vec()?;
        let sampled_after_trunc = bb.sample_from_last_hidden(SamplingParams::greedy())?;
        assert_bf16_bit_exact(
            &hidden_after_trunc,
            &hidden_at_10,
            "backbone post-truncate hidden bit-exact",
        );
        assert_eq!(sampled_after_trunc, sampled_at_10);
        Ok(())
    }

    #[test]
    fn test_metal_backbone_clear_and_reuse_kv_cache_zero_ghost_state() -> TestResult {
        let g = gpu();
        let dir = tempdir()?;
        write_tiny_backbone_dir(dir.path(), 16)?;
        let bb = Gemma4Backbone::load(Arc::clone(&g.dev), dir.path(), LoadOptions::default())?;
        let mut kv_reused = bb.allocate_kv_cache(128, 512)?;
        let mut kv_fresh = bb.allocate_kv_cache(128, 512)?;

        // Pollute kv_reused with 40 tokens of prompt A, then clear().
        let prompt_a: Vec<u32> = (10..50).collect();
        bb.prefill_tokens(
            &mut kv_reused,
            &prompt_a,
            &[],
            &text_cache_tokens(&prompt_a),
        )?;
        kv_reused.clear();
        assert_eq!(kv_reused.seq_len(), 0);

        // Run prompt B on both kv_reused and kv_fresh -> must be bit-exact!
        let prompt_b = [3_u32, 7, 11, 19, 29, 31, 37];
        let ct_b = text_cache_tokens(&prompt_b);
        bb.prefill_tokens(&mut kv_reused, &prompt_b, &[], &ct_b)?;
        let _ = bb.decode_step(&mut kv_reused, 41, SamplingParams::greedy())?;
        let h_reused = bb.last_hidden_vec()?;

        bb.prefill_tokens(&mut kv_fresh, &prompt_b, &[], &ct_b)?;
        let _ = bb.decode_step(&mut kv_fresh, 41, SamplingParams::greedy())?;
        let h_fresh = bb.last_hidden_vec()?;

        assert_bf16_bit_exact(&h_reused, &h_fresh, "backbone clear & reuse zero ghost");
        Ok(())
    }

    #[test]
    fn test_metal_backbone_sliding_overflow_truncate_needs_recompute_and_recovers() -> TestResult {
        let g = gpu();
        let dir = tempdir()?;
        write_tiny_backbone_dir(dir.path(), 8)?;
        let bb = Gemma4Backbone::load(Arc::clone(&g.dev), dir.path(), LoadOptions::default())?;
        let mut kv = bb.allocate_kv_cache(128, 1024)?;
        let ring_cap = kv.ring_capacity();

        // Advance logical seq_len past ring_cap + 20 so early ring slots are overwritten.
        let total = ring_cap + 20;
        let long_prompt: Vec<u32> = (0..total).map(|i| (i % 120 + 1) as u32).collect();
        let long_ct = text_cache_tokens(&long_prompt);
        bb.prefill_tokens(&mut kv, &long_prompt, &[], &long_ct)?;
        assert_eq!(kv.seq_len(), total);

        // Truncating to pos=10 requires [2..10), which was overwritten by ring wrap ->
        // NeedsRecompute!
        assert_eq!(
            kv.truncate(10),
            TruncateOutcome::NeedsRecompute { from_pos: 0 }
        );
        assert_eq!(kv.seq_len(), 0);

        // Re-prefill prefix and assert bit-exact parity with fresh KvCache.
        bb.prefill_tokens(&mut kv, &long_prompt[..10], &[], &long_ct[..10])?;
        let h_recovered = bb.last_hidden_vec()?;

        let mut kv_fresh = bb.allocate_kv_cache(128, 1024)?;
        bb.prefill_tokens(&mut kv_fresh, &long_prompt[..10], &[], &long_ct[..10])?;
        let h_fresh = bb.last_hidden_vec()?;
        assert_bf16_bit_exact(&h_recovered, &h_fresh, "recompute recovery bit-exact");
        Ok(())
    }

    #[test]
    fn test_metal_backbone_100_step_decode_sliding_wrap_monotonic_and_finite() -> TestResult {
        let g = gpu();
        let dir = tempdir()?;
        write_tiny_backbone_dir(dir.path(), 16)?;
        let bb = Gemma4Backbone::load(Arc::clone(&g.dev), dir.path(), LoadOptions::default())?;
        let mut kv = bb.allocate_kv_cache(64, 256)?; // starts at 64 -> triggers geometric growth past 64!

        let seed_prompt = [1_u32, 2, 3, 4];
        bb.prefill_tokens(&mut kv, &seed_prompt, &[], &text_cache_tokens(&seed_prompt))?;
        for step in 0..100_usize {
            let next_tok = ((step * 7 + 5) % 120 + 1) as u32;
            let _ = bb.decode_step(&mut kv, next_tok, SamplingParams::greedy())?;
            assert_eq!(kv.seq_len(), 4 + step + 1);
            if step % 25 == 24 {
                let h = bb.last_hidden_vec()?;
                assert!(
                    h.iter().all(|v| v.to_f32().is_finite()),
                    "non-finite hidden state at step {step}"
                );
            }
        }
        assert!(kv.full_capacity() >= 104);
        let tok = bb.sample_from_last_hidden(SamplingParams::greedy())?;
        assert!((tok as usize) < 128);
        Ok(())
    }

    #[test]
    fn test_metal_multithread_concurrent_context_and_kernel_isolation() -> TestResult {
        let g = gpu();
        let mut handles = Vec::new();
        for tid in 0..4_u64 {
            let dev = Arc::clone(&g.dev);
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                let k = Gemma4Kernels::load(dev.as_ref()).map_err(|e| e.to_string())?;
                let (m, n, kk) = (5_usize + tid as usize, 37_usize, 64_usize);
                let x = pseudo_bf16(m * kk, 7000 + tid * 100, 0.25);
                let w = pseudo_bf16(n * kk, 7050 + tid * 100, 0.25);
                let x_buf = alloc_nan_guarded_input_bf16(&dev, &x).map_err(|e| e.to_string())?;
                let w_buf = alloc_nan_guarded_input_bf16(&dev, &w).map_err(|e| e.to_string())?;
                let out_bytes = m * n * 2;
                let out = alloc_canary_out(&dev, out_bytes).map_err(|e| e.to_string())?;

                let mut want = vec![0.0_f64; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0_f64;
                        for j in 0..kk {
                            acc += f64::from(x[r * kk + j].to_f32())
                                * f64::from(w[c * kk + j].to_f32());
                        }
                        want[r * n + c] = acc;
                    }
                }
                for _ in 0..8 {
                    let mut batch = dev.begin_batch().map_err(|e| e.to_string())?;
                    k.linear_bf16(
                        &mut batch,
                        x_buf
                            .slice(GUARD_BYTES, x.len() * 2)
                            .map_err(|e| e.to_string())?,
                        w_buf
                            .slice(GUARD_BYTES, w.len() * 2)
                            .map_err(|e| e.to_string())?,
                        out.slice(GUARD_BYTES, out_bytes)
                            .map_err(|e| e.to_string())?,
                        m as u32,
                        n as u32,
                        kk as u32,
                    )
                    .map_err(|e| e.to_string())?;
                    batch.commit_and_wait().map_err(|e| e.to_string())?;
                    let got = bytes_to_bf16(
                        verify_canary_and_extract(&out, out_bytes, "mt_linear")
                            .map_err(|e| e.to_string())?,
                    );
                    assert_bf16_close(&got, &want, 6e-2, "mt_linear");
                }
                Ok(())
            }));
        }
        for h in handles {
            let r = h
                .join()
                .map_err(|_| std::io::Error::other("worker thread panicked"))?;
            r.map_err(std::io::Error::other)?;
        }
        Ok(())
    }
}
