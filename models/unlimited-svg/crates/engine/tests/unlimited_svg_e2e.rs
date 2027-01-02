//! Strictly orthogonal end-to-end integration tests for `unlimited-svg` (Domain D21 of VP-50).
//!
//! Covers raster image preprocessing (PNG/JPEG/BMP/RGB/RGBA, alpha compositing, aspect-preserving
//! gray padding, CHW normalization, corrupt/empty rejection), bicubic/linear positional embedding
//! interpolation, SVG extraction & XML well-formedness via `roxmltree`, path command grammar
//! (`M/L/C/Q/Z`), `viewBox` & coordinate bounds, XSS/script safety audit, config/precision/hub
//! local validation, and macOS Metal kernel parity (RMSNorm, LayerNorm, GELU/SwiGLU, Q8/Q4
//! requantization + linear, window partition roundtrip, argmax).

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

mod common;

use common::{
    TestResult, assert_preprocessed_canvas, encode_image, svg::scan_svg_active_content,
    write_stub_model_dir,
};
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use tensa_unlimited_svg::{
    core::{
        CoreError,
        preprocess::{
            flatten_alpha_onto_white, pad_to_canvas, preprocess_dynamic_image,
            rgb_to_normalized_chw,
        },
    },
    engine::{
        EngineConfig, Precision, StreamEvent, SvgEngine, TraceMetrics, TraceOptions, TraceResult,
        bicubic::{f32_to_bf16_vec, interpolate_1d_linear, interpolate_2d_bicubic_hwc},
        extract_and_validate_svg, extract_svg,
        hub::{ModelFiles, resolve_local_only},
        preprocess_bytes, preprocess_file, validate_and_analyze_svg,
    },
};

// ============================================================================
// 1. Raster Image Preprocessing & Interpolation (7 tests)
// ============================================================================

#[test]
fn e2e_preprocess_png_jpeg_bmp_rgb_rgba_bytes_and_file_roundtrip() -> TestResult {
    let rgb = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 32, Rgb([40, 120, 220])));
    let rgba = DynamicImage::ImageRgba8(RgbaImage::from_pixel(32, 64, Rgba([200, 50, 10, 255])));

    let png_bytes = encode_image(&rgba, ImageFormat::Png)?;
    let pre_png = preprocess_bytes(&png_bytes)?;
    assert_preprocessed_canvas(&pre_png, (32, 64));

    for fmt in [ImageFormat::Jpeg, ImageFormat::Bmp] {
        assert_eq!(
            preprocess_bytes(&encode_image(&rgb, fmt)?)?.orig_size,
            (64, 32)
        );
    }

    let dir = tempfile::tempdir()?;
    let img_path = dir.path().join("sample.png");
    std::fs::write(&img_path, &png_bytes)?;
    let pre_file = preprocess_file(&img_path)?;
    assert_eq!(pre_file.orig_size, pre_png.orig_size);
    assert_eq!(pre_file.chw_f32, pre_png.chw_f32);
    Ok(())
}

#[test]
fn e2e_preprocess_alpha_compositing_onto_white_exact_pil_formula() {
    let mut img = RgbaImage::new(3, 1);
    img.put_pixel(0, 0, Rgba([10, 20, 30, 0]));
    img.put_pixel(1, 0, Rgba([10, 20, 30, 255]));
    img.put_pixel(2, 0, Rgba([0, 100, 200, 128]));

    let flat = flatten_alpha_onto_white(&DynamicImage::ImageRgba8(img));
    assert_eq!(flat.get_pixel(0, 0).0, [255, 255, 255]);
    assert_eq!(flat.get_pixel(1, 0).0, [10, 20, 30]);
    let expected = [
        ((255u32 * 127 + 127) / 255) as u8,
        ((100u32 * 128 + 255 * 127 + 127) / 255) as u8,
        ((200u32 * 128 + 255 * 127 + 127) / 255) as u8,
    ];
    assert_eq!(flat.get_pixel(2, 0).0, expected);
}

#[test]
fn e2e_preprocess_aspect_ratio_landscape_and_portrait_gray_padding() {
    let pad_wide = pad_to_canvas(&RgbImage::from_pixel(400, 100, Rgb([20, 200, 40])), 128);
    assert_eq!(pad_wide.dimensions(), (128, 128));
    assert_eq!(pad_wide.get_pixel(64, 0).0, [127, 127, 127]);
    assert_eq!(pad_wide.get_pixel(64, 127).0, [127, 127, 127]);
    assert_eq!(pad_wide.get_pixel(64, 64).0, [20, 200, 40]);

    let pad_tall = pad_to_canvas(&RgbImage::from_pixel(100, 400, Rgb([220, 30, 180])), 128);
    assert_eq!(pad_tall.get_pixel(0, 64).0, [127, 127, 127]);
    assert_eq!(pad_tall.get_pixel(127, 64).0, [127, 127, 127]);
    assert_eq!(pad_tall.get_pixel(64, 64).0, [220, 30, 180]);
}

#[test]
fn e2e_preprocess_rgb_to_normalized_chw_planar_layout_and_extremes() {
    let mut rgb = RgbImage::new(2, 2);
    rgb.put_pixel(0, 0, Rgb([0, 255, 127]));
    rgb.put_pixel(1, 0, Rgb([255, 0, 255]));
    rgb.put_pixel(0, 1, Rgb([127, 127, 0]));
    rgb.put_pixel(1, 1, Rgb([0, 0, 0]));

    let chw = rgb_to_normalized_chw(&rgb);
    assert_eq!(chw.len(), 3 * 4);
    for (idx, want) in [
        (0, -1.0_f32),
        (1, 1.0),
        (4, 1.0),
        (5, -1.0),
        (8, 127.0 * 2.0 / 255.0 - 1.0),
        (9, 1.0),
        (11, -1.0),
    ] {
        assert!((chw[idx] - want).abs() < 1e-6);
    }
}

#[test]
fn e2e_preprocess_rejects_empty_corrupt_and_zero_dimension_images() -> TestResult {
    for bad in [
        &[][..],
        b"not a valid image payload",
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
    ] {
        assert!(preprocess_bytes(bad).is_err());
    }
    let zero_img = DynamicImage::ImageRgb8(RgbImage::new(0, 0));
    assert!(matches!(
        preprocess_dynamic_image(&zero_img),
        Err(CoreError::InvalidImageDimensions {
            width: 0,
            height: 0
        })
    ));
    let dir = tempfile::tempdir()?;
    assert!(preprocess_file(&dir.path().join("missing.png")).is_err());
    Ok(())
}

#[test]
fn e2e_bicubic_2d_interpolation_identity_constant_and_symmetry() {
    let src: Vec<f32> = (0..(8 * 8 * 3)).map(|i| (i as f32) * 0.1 - 3.0).collect();
    assert_eq!(interpolate_2d_bicubic_hwc(&src, 8, 8, 8, 8, 3), src);

    let constant = vec![2.25_f32; 8 * 8 * 4];
    let up = interpolate_2d_bicubic_hwc(&constant, 8, 8, 16, 16, 4);
    assert_eq!(up.len(), 16 * 16 * 4);
    assert!(up.iter().all(|&v| (v - 2.25).abs() < 1e-4));

    let down = interpolate_2d_bicubic_hwc(&up, 16, 16, 6, 6, 4);
    assert_eq!(down.len(), 6 * 6 * 4);
    assert!(down.iter().all(|&v| (v - 2.25).abs() < 1e-4));

    let mut sym = vec![0.0_f32; 16];
    for idx in [5, 6, 9, 10] {
        sym[idx] = 1.0;
    }
    let ups = interpolate_2d_bicubic_hwc(&sym, 4, 4, 8, 8, 1);
    for y in 0..8 {
        for x in 0..8 {
            assert!((ups[y * 8 + x] - ups[y * 8 + (7 - x)]).abs() < 1e-5);
            assert!((ups[y * 8 + x] - ups[(7 - y) * 8 + x]).abs() < 1e-5);
        }
    }
}

#[test]
fn e2e_linear_1d_interpolation_and_bf16_conversion_invariants() {
    let ramp: Vec<f32> = (0..10).map(|i| i as f32).collect();
    assert_eq!(interpolate_1d_linear(&ramp, 10, 10, 1), ramp);

    let up = interpolate_1d_linear(&ramp, 10, 20, 1);
    assert_eq!(up.len(), 20);
    assert!(up.windows(2).all(|w| w[0] <= w[1] + 1e-6));
    assert!(up.iter().all(|&v| (0.0..=9.0).contains(&v)));

    let bf16s = f32_to_bf16_vec(&up);
    assert_eq!(bf16s.len(), up.len());
    for (&f, &b) in up.iter().zip(&bf16s) {
        assert!((f - b.to_f32()).abs() < 0.05);
    }
}

// ============================================================================
// 2. SVG Extraction, XML Well-Formedness, Path Grammar & Security (9 tests)
// ============================================================================

#[test]
fn e2e_svg_extract_and_validate_multi_path_commands_m_l_c_q_z() -> TestResult {
    let raw = r##"<|assistant|>
```xml
<svg xmlns="http://www.w3.org/2000/svg" width="2048" height="2048" viewBox="0 0 2048 2048">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#112233"/>
      <stop offset="100%" stop-color="#445566"/>
    </linearGradient>
  </defs>
  <g id="layer0">
    <rect x="0" y="0" width="2048" height="2048" fill="url(#bg)"/>
    <path d="M 100 100 L 400 100 C 500 100 500 300 400 300 Q 250 400 100 300 Z" fill="#ff5500"/>
    <circle cx="1024" cy="1024" r="256" fill="#00aa88"/>
    <polygon points="800,200 900,400 700,400" fill="#ffffff"/>
  </g>
</svg>
```
Done."##;

    let (svg, stats) = extract_and_validate_svg(raw)?;
    assert!(svg.starts_with("<svg ") && svg.ends_with("</svg>"));
    assert_eq!(stats.bytes, svg.len());
    assert_eq!(stats.view_box.as_deref(), Some("0 0 2048 2048"));
    assert_eq!(stats.width.as_deref(), Some("2048"));
    assert_eq!(stats.height.as_deref(), Some("2048"));
    for tag in ["path", "rect", "circle", "polygon"] {
        assert_eq!(stats.tag_counts.get(tag), Some(&1));
    }
    assert_eq!(stats.total_elements, 10);

    let doc = roxmltree::Document::parse(&svg)?;
    let path_d = doc
        .descendants()
        .find(|n| n.tag_name().name() == "path")
        .and_then(|n| n.attribute("d"))
        .ok_or("missing path d attribute")?;
    for cmd in ['M', 'L', 'C', 'Q', 'Z'] {
        assert!(path_d.contains(cmd), "missing SVG path command {cmd}");
    }
    Ok(())
}

#[test]
fn e2e_svg_extract_handles_multiline_first_block_and_word_boundary() -> TestResult {
    let raw = "noise <svg\n\tviewBox=\"0 0 64 64\"><rect width=\"64\" height=\"64\"/></svg> mid \
               <svg><circle/></svg>";
    assert_eq!(
        extract_svg(raw)?,
        "<svg\n\tviewBox=\"0 0 64 64\"><rect width=\"64\" height=\"64\"/></svg>"
    );
    assert!(matches!(
        extract_svg("<svgfoo><rect/></svg>"),
        Err(CoreError::IncompleteSvg)
    ));
    Ok(())
}

#[test]
fn e2e_svg_rejects_unclosed_malformed_xml_and_non_svg_root() {
    for raw in [
        "<svg viewBox=\"0 0 10 10\"><path d=\"M0 0\"/>",
        "no svg anywhere",
    ] {
        assert!(matches!(extract_svg(raw), Err(CoreError::IncompleteSvg)));
    }
    for raw in [
        "<svg><g><rect/></svg>",
        "<svg><text title=\"a&b\">hi</text></svg>",
    ] {
        assert!(matches!(
            extract_and_validate_svg(raw),
            Err(CoreError::InvalidSvgXml(_))
        ));
    }
    assert!(matches!(
        validate_and_analyze_svg("<html><body><svg/></body></html>"),
        Err(CoreError::InvalidSvgXml(_))
    ));
}

#[test]
fn e2e_svg_viewbox_and_coordinate_bounds_verification() -> TestResult {
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">
        <rect x="12" y="24" width="500" height="300" fill="#123456"/>
        <path d="M 0 0 L 2048 0 L 2048 2048 L 0 2048 Z" fill="none"/>
    </svg>"##;
    let (_, stats) = extract_and_validate_svg(svg)?;
    let nums: Vec<f64> = stats
        .view_box
        .ok_or("missing viewBox")?
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(nums.len(), 4);
    assert!(nums[2] > 0.0 && nums[3] > 0.0);
    let (min_x, min_y, max_x, max_y) = (nums[0], nums[1], nums[0] + nums[2], nums[1] + nums[3]);

    let doc = roxmltree::Document::parse(svg)?;
    for node in doc.descendants().filter(|n| n.tag_name().name() == "rect") {
        let [x, y, w, h] =
            ["x", "y", "width", "height"].map(|a| node.attribute(a).unwrap_or("0").parse::<f64>());
        let (x, y, w, h) = (x?, y?, w?, h?);
        assert!(x >= min_x && y >= min_y && x + w <= max_x && y + h <= max_y);
    }
    Ok(())
}

#[test]
fn e2e_svg_xss_safety_audit_detects_script_and_event_handlers() -> TestResult {
    let clean = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M10 10 L90 90" stroke="#000000"/></svg>"##;
    assert!(scan_svg_active_content(clean)?.is_empty());

    for hostile in [
        r#"<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><rect/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><a href="javascript:alert(1)"><rect/></a></svg>"#,
    ] {
        assert!(!scan_svg_active_content(hostile)?.is_empty());
    }
    Ok(())
}

#[test]
fn e2e_svg_xml_entities_and_unicode_text_roundtrip() -> TestResult {
    let raw = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 100"><text x="10" y="50">Tensa &amp; Unlimited-SVG &lt;矢量图&gt;</text></svg>"#;
    let (svg, stats) = extract_and_validate_svg(raw)?;
    assert_eq!(stats.tag_counts.get("text"), Some(&1));
    let doc = roxmltree::Document::parse(&svg)?;
    let text_node = doc
        .descendants()
        .find(|n| n.tag_name().name() == "text")
        .and_then(|n| n.text())
        .ok_or("missing text content")?;
    assert_eq!(text_node, "Tensa & Unlimited-SVG <矢量图>");
    Ok(())
}

#[test]
fn e2e_svg_empty_root_element_stats_invariants() -> TestResult {
    let (svg, stats) = extract_and_validate_svg("<svg></svg>")?;
    assert_eq!(svg, "<svg></svg>");
    assert_eq!(stats.total_elements, 1);
    assert_eq!(stats.tag_counts.get("svg"), Some(&1));
    assert!(stats.view_box.is_none() && stats.width.is_none() && stats.height.is_none());
    Ok(())
}

#[test]
fn e2e_svg_nested_groups_and_color_palette_hex_attributes() -> TestResult {
    let palette = ["#0d1b2a", "#1b263b", "#415a77", "#778da9", "#e0e1dd"];
    let paths: String = palette
        .iter()
        .enumerate()
        .map(|(i, hex)| {
            let x = i * 40;
            format!(
                "<path d=\"M{x} 0 L{} 0 L{} 40 L{x} 40 Z\" fill=\"{hex}\"/>",
                x + 40,
                x + 40
            )
        })
        .collect();
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 200 40\"><g id=\"outer\"><g \
         id=\"palette\">{paths}</g></g></svg>"
    );
    let (_, stats) = extract_and_validate_svg(&svg)?;
    assert_eq!(stats.tag_counts.get("g"), Some(&2));
    assert_eq!(stats.tag_counts.get("path"), Some(&palette.len()));

    let doc = roxmltree::Document::parse(&svg)?;
    let fills: Vec<&str> = doc
        .descendants()
        .filter(|n| n.tag_name().name() == "path")
        .filter_map(|n| n.attribute("fill"))
        .collect();
    assert_eq!(fills, palette);
    Ok(())
}

#[test]
fn e2e_svg_stats_trace_result_and_stream_events_serde_roundtrip() -> TestResult {
    let metrics = TraceMetrics::new(12.5, 85.0, 40.0, 210.0, 347.5, 128, 609.5, Precision::Q8);
    let raw_svg = "<svg viewBox=\"0 0 10 10\"><path d=\"M0 0\"/></svg>";
    let (_, stats) = extract_and_validate_svg(raw_svg)?;
    let res = TraceResult::new(
        Some(raw_svg.to_owned()),
        raw_svg.to_owned(),
        Some(stats.clone()),
        (512, 512),
        metrics,
    );

    let round: TraceResult = serde_json::from_str(&serde_json::to_string(&res)?)?;
    assert_eq!(round.input_dimensions, (512, 512));
    assert_eq!(round.metrics.precision, Precision::Q8);
    assert_eq!(round.stats, Some(stats));

    for (ev, tag) in [
        (
            StreamEvent::VisionComplete {
                preprocess_ms: 1.0,
                vision_ms: 2.0,
                prefill_ms: 3.0,
            },
            "\"vision_complete\"",
        ),
        (
            StreamEvent::Token {
                text: "<path".to_owned(),
                tokens_generated: 5,
                tokens_per_sec: 120.0,
            },
            "\"token\"",
        ),
        (
            StreamEvent::Done {
                result: Box::new(round),
            },
            "\"done\"",
        ),
    ] {
        assert!(serde_json::to_string(&ev)?.contains(tag));
    }
    Ok(())
}

// ============================================================================
// 3. Config, Options, Precision, Hub Local Resolution & Quantization (5 tests)
// ============================================================================

#[test]
fn e2e_precision_parse_label_aliases_and_canonical_strings() {
    for (alias, expected) in [
        ("bf16", Precision::Bf16),
        ("NATIVE", Precision::Bf16),
        ("fp16", Precision::Bf16),
        ("q8", Precision::Q8),
        ("8bit", Precision::Q8),
        ("INT8", Precision::Q8),
        ("q4", Precision::Q4),
        ("4", Precision::Q4),
        ("int4", Precision::Q4),
    ] {
        assert_eq!(Precision::parse_label(alias), Some(expected));
    }
    assert_eq!(Precision::parse_label("fp32"), None);
    assert_eq!(
        [
            Precision::Bf16.as_str(),
            Precision::Q8.as_str(),
            Precision::Q4.as_str()
        ],
        ["bf16", "q8", "q4"]
    );
}

#[test]
fn e2e_trace_options_validation_boundaries() {
    assert!(TraceOptions::default().validate().is_ok());

    let mut opt = TraceOptions::default();
    opt.max_new_tokens = 1;
    opt.temperature = 0.0;
    opt.top_p = 1.0;
    assert!(opt.validate().is_ok());

    opt.max_new_tokens = 30_000;
    opt.temperature = 2.0;
    assert!(opt.validate().is_ok());

    let invalids: [fn(&mut TraceOptions); 8] = [
        |o| o.max_new_tokens = 0,
        |o| o.max_new_tokens = 30_001,
        |o| o.temperature = -0.01,
        |o| o.temperature = 2.01,
        |o| o.temperature = f32::NAN,
        |o| o.top_p = 0.0,
        |o| o.top_p = 1.01,
        |o| o.top_p = f32::INFINITY,
    ];
    for f in invalids {
        let mut bad = TraceOptions::default();
        f(&mut bad);
        assert!(
            bad.validate().is_err(),
            "expected validation failure for {bad:?}"
        );
    }
}

#[test]
fn e2e_engine_config_builder_and_hub_local_resolution() -> TestResult {
    let cfg = EngineConfig::default()
        .with_model("/tmp/custom-svg")
        .with_precision(Precision::Q4)
        .with_max_seq_len(4096);
    assert_eq!(cfg.model, "/tmp/custom-svg");
    assert_eq!(cfg.precision, Precision::Q4);
    assert_eq!(cfg.max_seq_len, 4096);

    let dir = tempfile::tempdir()?;
    assert!(ModelFiles::from_dir(dir.path()).is_err());
    std::fs::write(dir.path().join("config.json"), "{}")?;
    assert!(ModelFiles::from_dir(dir.path()).is_err());
    std::fs::write(dir.path().join("tokenizer.json"), "{}")?;
    assert!(ModelFiles::from_dir(dir.path()).is_err());
    std::fs::write(
        dir.path().join("model-00001-of-000001.safetensors"),
        b"stub",
    )?;

    let resolved = resolve_local_only(dir.path().to_str())?;
    assert_eq!(resolved.root_dir, dir.path());
    assert!(
        resolved.config_path.is_file()
            && resolved.tokenizer_path.is_file()
            && resolved.weights_path.is_file()
    );
    Ok(())
}

#[test]
fn e2e_svg_engine_from_dir_rejects_missing_and_corrupt_artifacts() -> TestResult {
    let empty = tempfile::tempdir()?;
    assert!(SvgEngine::from_dir(empty.path(), Precision::Bf16, 2048).is_err());

    let corrupt = tempfile::tempdir()?;
    write_stub_model_dir(corrupt.path(), "{bad", "{bad", b"bad")?;
    assert!(SvgEngine::from_dir(corrupt.path(), Precision::Q8, 2048).is_err());
    Ok(())
}

#[test]
fn e2e_raster_color_palette_quantization_preserves_distinct_levels() -> TestResult {
    let mut img = RgbImage::new(64, 64);
    let colors = [
        Rgb([0u8, 0, 0]),
        Rgb([255, 0, 0]),
        Rgb([0, 255, 0]),
        Rgb([0, 0, 255]),
    ];
    for y in 0..64 {
        for x in 0..64 {
            img.put_pixel(
                x,
                y,
                colors[(usize::from(y >= 32) << 1) | usize::from(x >= 32)],
            );
        }
    }
    let pre = preprocess_dynamic_image(&DynamicImage::ImageRgb8(img))?;
    let (side, plane) = (pre.canvas_size as usize, (pre.canvas_size as usize).pow(2));
    for (qx, qy, signs, name) in [
        (0usize, 0usize, [-1.0_f32, -1.0, -1.0], "black"),
        (1, 0, [1.0, -1.0, -1.0], "red"),
        (0, 1, [-1.0, 1.0, -1.0], "green"),
        (1, 1, [-1.0, -1.0, 1.0], "blue"),
    ] {
        let i = (qy * (side / 2) + side / 4) * side + (qx * (side / 2) + side / 4);
        for (ch, s) in signs.into_iter().enumerate() {
            assert!(
                pre.chw_f32[ch * plane + i] * s > 0.95,
                "quadrant ({qx},{qy}) must be {name}"
            );
        }
    }
    Ok(())
}

// ============================================================================
// 4. macOS Metal Runtime Kernel Parity (4 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod macos_metal_e2e {
    use half::bf16;
    use tensa_unlimited_svg::{
        engine::Precision,
        metal_runtime::{DeviceBuffer, WeightMatrix, ops},
    };

    use super::common::{
        TestResult,
        cpu_ref::{layer_norm_f32, matmul_nt_f32, rms_norm_f32},
        max_abs_diff_f32,
        metal::{alloc_s, ctx, read_bf16, read_bf16_raw, run_batch},
        to_bf16, wave_bf16,
    };

    #[test]
    fn e2e_unlimited_svg_metal_rmsnorm_and_layernorm_parity() -> TestResult {
        let c = ctx();
        let (rows, dim, eps) = (4usize, 64usize, 1e-5_f32);
        let x_bf16 = wave_bf16(rows * dim, 0.17, 1.2, false);
        let w_bf16 = to_bf16(
            &(0..dim)
                .map(|k| 0.9 + (k as f32) * 0.005)
                .collect::<Vec<_>>(),
        );
        let b_bf16 = to_bf16(
            &(0..dim)
                .map(|k| -0.1 + (k as f32) * 0.003)
                .collect::<Vec<_>>(),
        );

        let xb = c.buffer_from_slice(&x_bf16)?;
        let wb = c.buffer_from_slice(&w_bf16)?;
        let bb = c.buffer_from_slice(&b_bf16)?;
        let rms_out = alloc_s(c, rows * dim * 2)?;
        let ln_out = alloc_s(c, rows * dim * 2)?;

        run_batch(c, |b| {
            ops::rms_norm_bf16(c, b, xb.view(), wb.view(), rms_out.view(), rows, dim, eps)?;
            ops::layer_norm_bf16(
                c,
                b,
                xb.view(),
                wb.view(),
                bb.view(),
                ln_out.view(),
                rows,
                dim,
                eps,
            )?;
            Ok(())
        })?;

        let got_rms = read_bf16(&rms_out, rows * dim)?;
        let got_ln = read_bf16(&ln_out, rows * dim)?;
        for r in 0..rows {
            let row: Vec<f32> = x_bf16[r * dim..(r + 1) * dim]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let exp_rms = rms_norm_f32(&row, &w_bf16, eps);
            let exp_ln = layer_norm_f32(&row, &w_bf16, &b_bf16, eps);
            assert!(max_abs_diff_f32(&got_rms[r * dim..(r + 1) * dim], &exp_rms) < 3e-2);
            assert!(max_abs_diff_f32(&got_ln[r * dim..(r + 1) * dim], &exp_ln) < 3e-2);
        }
        Ok(())
    }

    #[test]
    fn e2e_unlimited_svg_metal_quick_gelu_swiglu_and_residual_add_parity() -> TestResult {
        let c = ctx();
        let n = 64usize;
        let a_bf16 = to_bf16(&(0..n).map(|i| (i as f32 - 32.0) * 0.1).collect::<Vec<_>>());
        let b_bf16 = wave_bf16(n, 0.13, 1.0, true);

        let qgelu = c.buffer_from_slice(&a_bf16)?;
        let res_dst = c.buffer_from_slice(&a_bf16)?;
        let gate = c.buffer_from_slice(&a_bf16)?;
        let up = c.buffer_from_slice(&b_bf16)?;
        let sw_out = alloc_s(c, n * 2)?;

        run_batch(c, |b| {
            ops::quick_gelu_bf16(c, b, qgelu.view(), n)?;
            ops::residual_add_bf16(c, b, res_dst.view(), up.view(), n)?;
            ops::swiglu_bf16(c, b, gate.view(), up.view(), sw_out.view(), n)?;
            Ok(())
        })?;

        let got_qg = read_bf16(&qgelu, n)?;
        let got_res = read_bf16(&res_dst, n)?;
        let got_sw = read_bf16(&sw_out, n)?;
        for i in 0..n {
            let (a, b) = (a_bf16[i].to_f32(), b_bf16[i].to_f32());
            assert!((got_qg[i] - a / (1.0 + (-1.702 * a).exp())).abs() < 3e-2);
            assert!((got_res[i] - (a + b)).abs() < 3e-2);
            assert!((got_sw[i] - (a / (1.0 + (-a).exp())) * b).abs() < 3e-2);
        }
        Ok(())
    }

    #[test]
    fn e2e_unlimited_svg_metal_linear_bf16_q8_q4_parity() -> TestResult {
        let c = ctx();
        let (m, n, k) = (2usize, 16usize, 64usize);
        let x_bf16 = wave_bf16(m * k, 0.11, 0.5, false);
        let w_bf16 = wave_bf16(n * k, 0.07, 0.4, true);
        let expected = matmul_nt_f32(&x_bf16, &w_bf16, None, m, n, k);
        let xb = c.buffer_from_slice(&x_bf16)?;

        for (prec, tol) in [
            (Precision::Bf16, 5e-2_f32),
            (Precision::Q8, 8e-2),
            (Precision::Q4, 0.30),
        ] {
            let wm = WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&w_bf16)?, n, k, prec)?;
            let yb = alloc_s(c, m * n * 2)?;
            run_batch(c, |b| {
                ops::linear_weight(c, b, xb.view(), &wm, yb.view(), m)?;
                Ok(())
            })?;
            let max_err = max_abs_diff_f32(&read_bf16(&yb, m * n)?, &expected);
            assert!(max_err < tol, "prec={prec:?} max_err={max_err} tol={tol}");
        }
        Ok(())
    }

    #[test]
    fn e2e_unlimited_svg_metal_window_partition_roundtrip_and_argmax() -> TestResult {
        let c = ctx();
        let (h, w, hp, wp, ws, ch) = (6usize, 6usize, 8usize, 8usize, 4usize, 8usize);
        let input = to_bf16(
            &(0..(h * w * ch))
                .map(|i| (i as f32) * 0.03 - 1.0)
                .collect::<Vec<_>>(),
        );
        let xb = c.buffer_from_slice(&input)?;
        let win = alloc_s(c, hp * wp * ch * 2)?;
        let out = alloc_s(c, h * w * ch * 2)?;

        let vocab = 1024usize;
        let mut logits = vec![bf16::from_f32(-2.0); vocab];
        logits[731] = bf16::from_f32(9.5);
        let lb = c.buffer_from_slice(&logits)?;
        let bv = alloc_s(c, 256 * 4)?;
        let bi = alloc_s(c, 256 * 4)?;
        let tok = alloc_s(c, 4)?;

        run_batch(c, |b| {
            ops::window_partition_bf16(c, b, xb.view(), win.view(), h, w, hp, wp, ws, ch)?;
            ops::window_unpartition_bf16(c, b, win.view(), out.view(), h, w, hp, wp, ws, ch)?;
            ops::argmax_bf16(c, b, lb.view(), bv.view(), bi.view(), tok.view(), vocab)?;
            Ok(())
        })?;

        assert_eq!(read_bf16_raw(&out, h * w * ch)?, input);
        assert_eq!(tok.read_scalar::<u32>(0)?, 731);
        Ok(())
    }
}
