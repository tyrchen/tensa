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

use std::{collections::BTreeMap, io::Cursor};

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
        CANVAS_SIZE, EngineConfig, Precision, StreamEvent, SvgEngine, TraceMetrics, TraceOptions,
        TraceResult,
        bicubic::{f32_to_bf16_vec, interpolate_1d_linear, interpolate_2d_bicubic_hwc},
        extract_and_validate_svg, extract_svg,
        hub::{ModelFiles, resolve_local_only},
        preprocess_bytes, preprocess_file, validate_and_analyze_svg,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn encode_image(
    img: &DynamicImage,
    format: ImageFormat,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, format)?;
    Ok(cursor.into_inner())
}

fn audit_svg_xss_safe(svg: &str) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let doc = roxmltree::Document::parse(svg)?;
    let mut findings = Vec::new();
    for node in doc.descendants().filter(|n| n.is_element()) {
        let tag = node.tag_name().name().to_ascii_lowercase();
        if matches!(
            tag.as_str(),
            "script" | "foreignobject" | "iframe" | "object" | "embed"
        ) {
            findings.push(format!("forbidden element <{tag}>"));
        }
        for attr in node.attributes() {
            let name = attr.name().to_ascii_lowercase();
            let val = attr.value().trim().to_ascii_lowercase();
            if name.starts_with("on") {
                findings.push(format!("event handler attribute {name}"));
            }
            if matches!(name.as_str(), "href" | "xlink:href")
                && (val.starts_with("javascript:") || val.starts_with("data:text/html"))
            {
                findings.push(format!("unsafe href scheme on {name}"));
            }
        }
    }
    Ok(findings)
}

// ============================================================================
// 1. Raster Image Preprocessing & Interpolation (7 tests)
// ============================================================================

#[test]
fn e2e_preprocess_png_jpeg_bmp_rgb_rgba_bytes_and_file_roundtrip() -> TestResult {
    let rgb = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 32, Rgb([40, 120, 220])));
    let rgba = DynamicImage::ImageRgba8(RgbaImage::from_pixel(32, 64, Rgba([200, 50, 10, 255])));

    let png_bytes = encode_image(&rgba, ImageFormat::Png)?;
    let jpeg_bytes = encode_image(&rgb, ImageFormat::Jpeg)?;
    let bmp_bytes = encode_image(&rgb, ImageFormat::Bmp)?;

    let pre_png = preprocess_bytes(&png_bytes)?;
    assert_eq!(pre_png.orig_size, (32, 64));
    assert_eq!(pre_png.canvas_size, CANVAS_SIZE);
    assert_eq!(
        pre_png.chw_f32.len(),
        3 * (CANVAS_SIZE as usize) * (CANVAS_SIZE as usize)
    );
    assert!(
        pre_png
            .chw_f32
            .iter()
            .all(|&v| v.is_finite() && (-1.001..=1.001).contains(&v))
    );

    let pre_jpg = preprocess_bytes(&jpeg_bytes)?;
    assert_eq!(pre_jpg.orig_size, (64, 32));
    let pre_bmp = preprocess_bytes(&bmp_bytes)?;
    assert_eq!(pre_bmp.orig_size, (64, 32));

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
    img.put_pixel(0, 0, Rgba([10, 20, 30, 0])); // fully transparent -> solid white
    img.put_pixel(1, 0, Rgba([10, 20, 30, 255])); // opaque -> exact color
    img.put_pixel(2, 0, Rgba([0, 100, 200, 128])); // semi-transparent -> exact PIL blend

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
    // Landscape 400x100 -> fits 128x32 centered vertically; top/bottom borders must be gray.
    let wide = RgbImage::from_pixel(400, 100, Rgb([20, 200, 40]));
    let pad_wide = pad_to_canvas(&wide, 128);
    assert_eq!(pad_wide.dimensions(), (128, 128));
    assert_eq!(pad_wide.get_pixel(64, 0).0, [127, 127, 127]);
    assert_eq!(pad_wide.get_pixel(64, 127).0, [127, 127, 127]);
    assert_eq!(pad_wide.get_pixel(64, 64).0, [20, 200, 40]);

    // Portrait 100x400 -> fits 32x128 centered horizontally; left/right borders must be gray.
    let tall = RgbImage::from_pixel(100, 400, Rgb([220, 30, 180]));
    let pad_tall = pad_to_canvas(&tall, 128);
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
    // R plane [0..4]
    assert!((chw[0] - (-1.0)).abs() < 1e-6);
    assert!((chw[1] - 1.0).abs() < 1e-6);
    // G plane [4..8]
    assert!((chw[4] - 1.0).abs() < 1e-6);
    assert!((chw[5] - (-1.0)).abs() < 1e-6);
    // B plane [8..12]
    assert!((chw[8] - (127.0 * 2.0 / 255.0 - 1.0)).abs() < 1e-6);
    assert!((chw[9] - 1.0).abs() < 1e-6);
    assert!((chw[11] - (-1.0)).abs() < 1e-6);
}

#[test]
fn e2e_preprocess_rejects_empty_corrupt_and_zero_dimension_images() -> TestResult {
    assert!(preprocess_bytes(&[]).is_err());
    assert!(preprocess_bytes(b"not a valid image payload").is_err());
    // Truncated PNG signature only.
    assert!(preprocess_bytes(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]).is_err());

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
    // Identity preserves values bit-exactly.
    let src: Vec<f32> = (0..(8 * 8 * 3)).map(|i| (i as f32) * 0.1 - 3.0).collect();
    assert_eq!(interpolate_2d_bicubic_hwc(&src, 8, 8, 8, 8, 3), src);

    // Upsampling and downsampling preserve constant fields.
    let constant = vec![2.25_f32; 8 * 8 * 4];
    let up = interpolate_2d_bicubic_hwc(&constant, 8, 8, 16, 16, 4);
    assert_eq!(up.len(), 16 * 16 * 4);
    assert!(up.iter().all(|&v| (v - 2.25).abs() < 1e-4));

    let down = interpolate_2d_bicubic_hwc(&up, 16, 16, 6, 6, 4);
    assert_eq!(down.len(), 6 * 6 * 4);
    assert!(down.iter().all(|&v| (v - 2.25).abs() < 1e-4));

    // Symmetric 2D bump stays symmetric after 2D bicubic upsampling.
    let mut sym = vec![0.0_f32; 4 * 4];
    sym[5] = 1.0;
    sym[6] = 1.0;
    sym[9] = 1.0;
    sym[10] = 1.0;
    let ups = interpolate_2d_bicubic_hwc(&sym, 4, 4, 8, 8, 1);
    for y in 0..8 {
        for x in 0..8 {
            assert!(
                (ups[y * 8 + x] - ups[y * 8 + (7 - x)]).abs() < 1e-5,
                "horizontal asymmetry at ({x},{y})"
            );
            assert!(
                (ups[y * 8 + x] - ups[(7 - y) * 8 + x]).abs() < 1e-5,
                "vertical asymmetry at ({x},{y})"
            );
        }
    }
}

#[test]
fn e2e_linear_1d_interpolation_and_bf16_conversion_invariants() {
    let ramp: Vec<f32> = (0..10).map(|i| i as f32).collect();
    assert_eq!(interpolate_1d_linear(&ramp, 10, 10, 1), ramp);

    let up = interpolate_1d_linear(&ramp, 10, 20, 1);
    assert_eq!(up.len(), 20);
    // Monotonically non-decreasing and bounded by [0.0, 9.0].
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
    assert!(svg.starts_with("<svg "));
    assert!(svg.ends_with("</svg>"));
    assert_eq!(stats.bytes, svg.len());
    assert_eq!(stats.view_box.as_deref(), Some("0 0 2048 2048"));
    assert_eq!(stats.width.as_deref(), Some("2048"));
    assert_eq!(stats.height.as_deref(), Some("2048"));
    assert_eq!(stats.tag_counts.get("path"), Some(&1));
    assert_eq!(stats.tag_counts.get("rect"), Some(&1));
    assert_eq!(stats.tag_counts.get("circle"), Some(&1));
    assert_eq!(stats.tag_counts.get("polygon"), Some(&1));
    assert_eq!(stats.total_elements, 10);

    // Independently verify well-formed XML and path commands via roxmltree.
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
    // Multiline <svg\n ...> extracts cleanly and picks ONLY the first </svg>.
    let raw = "noise <svg\n\tviewBox=\"0 0 64 64\"><rect width=\"64\" height=\"64\"/></svg> mid \
               <svg><circle/></svg>";
    let extracted = extract_svg(raw)?;
    assert_eq!(
        extracted,
        "<svg\n\tviewBox=\"0 0 64 64\"><rect width=\"64\" height=\"64\"/></svg>"
    );

    // Non-word-boundary <svgfoo> must be rejected.
    assert!(matches!(
        extract_svg("<svgfoo><rect/></svg>"),
        Err(CoreError::IncompleteSvg)
    ));
    Ok(())
}

#[test]
fn e2e_svg_rejects_unclosed_malformed_xml_and_non_svg_root() {
    assert!(matches!(
        extract_svg("<svg viewBox=\"0 0 10 10\"><path d=\"M0 0\"/>"),
        Err(CoreError::IncompleteSvg)
    ));
    assert!(matches!(
        extract_svg("no svg anywhere"),
        Err(CoreError::IncompleteSvg)
    ));
    // Mismatched closing tag.
    assert!(matches!(
        extract_and_validate_svg("<svg><g><rect/></svg>"),
        Err(CoreError::InvalidSvgXml(_))
    ));
    // Unescaped ampersand in attribute.
    assert!(matches!(
        extract_and_validate_svg("<svg><text title=\"a&b\">hi</text></svg>"),
        Err(CoreError::InvalidSvgXml(_))
    ));
    // Valid XML whose root is not <svg>.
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
    let vb = stats.view_box.ok_or("missing viewBox")?;
    let nums: Vec<f64> = vb
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(nums.len(), 4);
    assert!(nums[2] > 0.0 && nums[3] > 0.0);
    let (min_x, min_y, max_x, max_y) = (nums[0], nums[1], nums[0] + nums[2], nums[1] + nums[3]);

    let doc = roxmltree::Document::parse(svg)?;
    for node in doc.descendants().filter(|n| n.tag_name().name() == "rect") {
        let x: f64 = node.attribute("x").unwrap_or("0").parse()?;
        let y: f64 = node.attribute("y").unwrap_or("0").parse()?;
        let w: f64 = node.attribute("width").unwrap_or("0").parse()?;
        let h: f64 = node.attribute("height").unwrap_or("0").parse()?;
        assert!(x >= min_x && y >= min_y && x + w <= max_x && y + h <= max_y);
    }
    Ok(())
}

#[test]
fn e2e_svg_xss_safety_audit_detects_script_and_event_handlers() -> TestResult {
    let clean_svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
        <path d="M10 10 L90 90" stroke="#000000"/>
    </svg>"##;
    assert!(audit_svg_xss_safe(clean_svg)?.is_empty());

    let hostile_script =
        r#"<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>"#;
    assert!(!audit_svg_xss_safe(hostile_script)?.is_empty());

    let hostile_onload =
        r#"<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><rect/></svg>"#;
    assert!(!audit_svg_xss_safe(hostile_onload)?.is_empty());

    let hostile_href = r#"<svg xmlns="http://www.w3.org/2000/svg"><a href="javascript:alert(1)"><rect/></a></svg>"#;
    assert!(!audit_svg_xss_safe(hostile_href)?.is_empty());
    Ok(())
}

#[test]
fn e2e_svg_xml_entities_and_unicode_text_roundtrip() -> TestResult {
    let raw = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 100">
        <text x="10" y="50">Tensa &amp; Unlimited-SVG &lt;矢量图&gt;</text>
    </svg>"#;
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
    assert!(stats.view_box.is_none());
    assert!(stats.width.is_none());
    assert!(stats.height.is_none());
    Ok(())
}

#[test]
fn e2e_svg_nested_groups_and_color_palette_hex_attributes() -> TestResult {
    let palette = ["#0d1b2a", "#1b263b", "#415a77", "#778da9", "#e0e1dd"];
    let mut paths = String::new();
    for (idx, hex) in palette.iter().enumerate() {
        let x = idx * 40;
        paths.push_str(&format!(
            "<path d=\"M{x} 0 L{} 0 L{} 40 L{x} 40 Z\" fill=\"{hex}\"/>",
            x + 40,
            x + 40
        ));
    }
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 200 40\"><g id=\"outer\"><g \
         id=\"palette\">{paths}</g></g></svg>"
    );
    let (_, stats) = extract_and_validate_svg(&svg)?;
    assert_eq!(stats.tag_counts.get("g"), Some(&2));
    assert_eq!(stats.tag_counts.get("path"), Some(&palette.len()));

    let doc = roxmltree::Document::parse(&svg)?;
    let extracted_fills: Vec<&str> = doc
        .descendants()
        .filter(|n| n.tag_name().name() == "path")
        .filter_map(|n| n.attribute("fill"))
        .collect();
    assert_eq!(extracted_fills, palette);
    Ok(())
}

#[test]
fn e2e_svg_stats_trace_result_and_stream_events_serde_roundtrip() -> TestResult {
    let mut tags = BTreeMap::new();
    tags.insert("svg".to_owned(), 1);
    tags.insert("path".to_owned(), 4);
    let metrics = TraceMetrics::new(12.5, 85.0, 40.0, 210.0, 347.5, 128, 609.5, Precision::Q8);
    let (_, stats) =
        extract_and_validate_svg("<svg viewBox=\"0 0 10 10\"><path d=\"M0 0\"/></svg>")?;
    let res = TraceResult::new(
        Some("<svg viewBox=\"0 0 10 10\"><path d=\"M0 0\"/></svg>".to_owned()),
        "<svg viewBox=\"0 0 10 10\"><path d=\"M0 0\"/></svg>".to_owned(),
        Some(stats.clone()),
        (512, 512),
        metrics,
    );

    let json = serde_json::to_string(&res)?;
    let round: TraceResult = serde_json::from_str(&json)?;
    assert_eq!(round.input_dimensions, (512, 512));
    assert_eq!(round.metrics.precision, Precision::Q8);
    assert_eq!(round.stats, Some(stats));

    let ev_vis = StreamEvent::VisionComplete {
        preprocess_ms: 1.0,
        vision_ms: 2.0,
        prefill_ms: 3.0,
    };
    let ev_tok = StreamEvent::Token {
        text: "<path".to_owned(),
        tokens_generated: 5,
        tokens_per_sec: 120.0,
    };
    let ev_done = StreamEvent::Done {
        result: Box::new(round),
    };
    assert!(serde_json::to_string(&ev_vis)?.contains("\"vision_complete\""));
    assert!(serde_json::to_string(&ev_tok)?.contains("\"token\""));
    assert!(serde_json::to_string(&ev_done)?.contains("\"done\""));
    let _ = tags;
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
    assert_eq!(Precision::Bf16.as_str(), "bf16");
    assert_eq!(Precision::Q8.as_str(), "q8");
    assert_eq!(Precision::Q4.as_str(), "q4");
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

    for bad in [
        {
            let mut o = TraceOptions::default();
            o.max_new_tokens = 0;
            o
        },
        {
            let mut o = TraceOptions::default();
            o.max_new_tokens = 30_001;
            o
        },
        {
            let mut o = TraceOptions::default();
            o.temperature = -0.01;
            o
        },
        {
            let mut o = TraceOptions::default();
            o.temperature = 2.01;
            o
        },
        {
            let mut o = TraceOptions::default();
            o.temperature = f32::NAN;
            o
        },
        {
            let mut o = TraceOptions::default();
            o.top_p = 0.0;
            o
        },
        {
            let mut o = TraceOptions::default();
            o.top_p = 1.01;
            o
        },
        {
            let mut o = TraceOptions::default();
            o.top_p = f32::INFINITY;
            o
        },
    ] {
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
    assert!(resolved.config_path.is_file());
    assert!(resolved.tokenizer_path.is_file());
    assert!(resolved.weights_path.is_file());
    Ok(())
}

#[test]
fn e2e_svg_engine_from_dir_rejects_missing_and_corrupt_artifacts() -> TestResult {
    let empty = tempfile::tempdir()?;
    assert!(SvgEngine::from_dir(empty.path(), Precision::Bf16, 2048).is_err());

    // Directory with corrupt config/tokenizer/safetensors must fail cleanly without panic.
    let corrupt = tempfile::tempdir()?;
    std::fs::write(corrupt.path().join("config.json"), "{bad")?;
    std::fs::write(corrupt.path().join("tokenizer.json"), "{bad")?;
    std::fs::write(
        corrupt.path().join("model-00001-of-000001.safetensors"),
        b"bad",
    )?;
    assert!(SvgEngine::from_dir(corrupt.path(), Precision::Q8, 2048).is_err());
    Ok(())
}

#[test]
fn e2e_raster_color_palette_quantization_preserves_distinct_levels() -> TestResult {
    // 4-quadrant flat-color synthetic graphic quantized to 4 palette colors.
    let mut img = RgbImage::new(64, 64);
    let colors = [
        Rgb([0u8, 0, 0]),
        Rgb([255, 0, 0]),
        Rgb([0, 255, 0]),
        Rgb([0, 0, 255]),
    ];
    for y in 0..64 {
        for x in 0..64 {
            let idx = (usize::from(y >= 32) << 1) | usize::from(x >= 32);
            img.put_pixel(x, y, colors[idx]);
        }
    }
    let pre = preprocess_dynamic_image(&DynamicImage::ImageRgb8(img))?;
    let side = pre.canvas_size as usize;
    let plane = side * side;
    // Sample the centers of all 4 quadrants in the 2048x2048 CHW tensor.
    let sample = |qx: usize, qy: usize| -> (f32, f32, f32) {
        let px = qx * (side / 2) + side / 4;
        let py = qy * (side / 2) + side / 4;
        let i = py * side + px;
        (
            pre.chw_f32[i],
            pre.chw_f32[plane + i],
            pre.chw_f32[2 * plane + i],
        )
    };
    let (r0, g0, b0) = sample(0, 0);
    assert!(
        r0 < -0.95 && g0 < -0.95 && b0 < -0.95,
        "top-left must be black"
    );
    let (r1, g1, b1) = sample(1, 0);
    assert!(
        r1 > 0.95 && g1 < -0.95 && b1 < -0.95,
        "top-right must be red"
    );
    let (r2, g2, b2) = sample(0, 1);
    assert!(
        r2 < -0.95 && g2 > 0.95 && b2 < -0.95,
        "bottom-left must be green"
    );
    let (r3, g3, b3) = sample(1, 1);
    assert!(
        r3 < -0.95 && g3 < -0.95 && b3 > 0.95,
        "bottom-right must be blue"
    );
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
        metal_runtime::{CommandList, DeviceBuffer, MetalContext, StorageMode, WeightMatrix, ops},
    };

    use super::TestResult;

    fn read_bf16_vec(
        buf: &tensa_unlimited_svg::metal_runtime::MetalBuffer,
        len: usize,
    ) -> Result<Vec<bf16>, Box<dyn std::error::Error>> {
        let mut out = vec![bf16::ZERO; len];
        buf.read_into(&mut out)?;
        Ok(out)
    }

    #[test]
    fn e2e_unlimited_svg_metal_rmsnorm_and_layernorm_parity() -> TestResult {
        let ctx = MetalContext::new()?;
        let rows = 4usize;
        let dim = 64usize;
        let eps = 1e-5_f32;

        let x_f32: Vec<f32> = (0..(rows * dim))
            .map(|i| ((i as f32) * 0.17).sin() * 1.2)
            .collect();
        let w_f32: Vec<f32> = (0..dim).map(|c| 0.9 + (c as f32) * 0.005).collect();
        let b_f32: Vec<f32> = (0..dim).map(|c| -0.1 + (c as f32) * 0.003).collect();

        let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let b_bf16: Vec<bf16> = b_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        let x_buf = ctx.buffer_from_slice(&x_bf16)?;
        let w_buf = ctx.buffer_from_slice(&w_bf16)?;
        let b_buf = ctx.buffer_from_slice(&b_bf16)?;
        let rms_out = ctx.alloc_buffer(rows * dim * 2, StorageMode::Shared)?;
        let ln_out = ctx.alloc_buffer(rows * dim * 2, StorageMode::Shared)?;

        let mut batch = ctx.begin_batch()?;
        ops::rms_norm_bf16(
            &ctx,
            &mut batch,
            x_buf.view(),
            w_buf.view(),
            rms_out.view(),
            rows,
            dim,
            eps,
        )?;
        ops::layer_norm_bf16(
            &ctx,
            &mut batch,
            x_buf.view(),
            w_buf.view(),
            b_buf.view(),
            ln_out.view(),
            rows,
            dim,
            eps,
        )?;
        batch.commit_and_wait()?;

        let got_rms = read_bf16_vec(&rms_out, rows * dim)?;
        let got_ln = read_bf16_vec(&ln_out, rows * dim)?;
        for r in 0..rows {
            let row: Vec<f32> = x_bf16[r * dim..(r + 1) * dim]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let mean = row.iter().sum::<f32>() / dim as f32;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let inv_std = 1.0 / (var + eps).sqrt();
            let rms_inv = 1.0 / (row.iter().map(|&v| v * v).sum::<f32>() / dim as f32 + eps).sqrt();
            for c in 0..dim {
                let exp_rms = row[c] * rms_inv * w_bf16[c].to_f32();
                let exp_ln = (row[c] - mean) * inv_std * w_bf16[c].to_f32() + b_bf16[c].to_f32();
                assert!((got_rms[r * dim + c].to_f32() - exp_rms).abs() < 3e-2);
                assert!((got_ln[r * dim + c].to_f32() - exp_ln).abs() < 3e-2);
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_unlimited_svg_metal_quick_gelu_swiglu_and_residual_add_parity() -> TestResult {
        let ctx = MetalContext::new()?;
        let n = 64usize;
        let a_bf16: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32((i as f32 - 32.0) * 0.1))
            .collect();
        let b_bf16: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32(((i as f32) * 0.13).cos()))
            .collect();

        let qgelu_buf = ctx.buffer_from_slice(&a_bf16)?;
        let res_dst = ctx.buffer_from_slice(&a_bf16)?;
        let gate_buf = ctx.buffer_from_slice(&a_bf16)?;
        let up_buf = ctx.buffer_from_slice(&b_bf16)?;
        let swiglu_out = ctx.alloc_buffer(n * 2, StorageMode::Shared)?;

        let mut batch = ctx.begin_batch()?;
        ops::quick_gelu_bf16(&ctx, &mut batch, qgelu_buf.view(), n)?;
        ops::residual_add_bf16(&ctx, &mut batch, res_dst.view(), up_buf.view(), n)?;
        ops::swiglu_bf16(
            &ctx,
            &mut batch,
            gate_buf.view(),
            up_buf.view(),
            swiglu_out.view(),
            n,
        )?;
        batch.commit_and_wait()?;

        let got_qg = read_bf16_vec(&qgelu_buf, n)?;
        let got_res = read_bf16_vec(&res_dst, n)?;
        let got_sw = read_bf16_vec(&swiglu_out, n)?;
        for i in 0..n {
            let a = a_bf16[i].to_f32();
            let b = b_bf16[i].to_f32();
            let exp_qg = a / (1.0 + (-1.702 * a).exp());
            let exp_sw = (a / (1.0 + (-a).exp())) * b;
            assert!((got_qg[i].to_f32() - exp_qg).abs() < 3e-2);
            assert!((got_res[i].to_f32() - (a + b)).abs() < 3e-2);
            assert!((got_sw[i].to_f32() - exp_sw).abs() < 3e-2);
        }
        Ok(())
    }

    #[test]
    fn e2e_unlimited_svg_metal_linear_bf16_q8_q4_parity() -> TestResult {
        let ctx = MetalContext::new()?;
        let m = 2usize;
        let n = 16usize;
        let k = 64usize; // multiple of QUANT_GROUP_SIZE = 64

        let x_bf16: Vec<bf16> = (0..(m * k))
            .map(|i| bf16::from_f32(((i as f32) * 0.11).sin() * 0.5))
            .collect();
        let w_bf16: Vec<bf16> = (0..(n * k))
            .map(|i| bf16::from_f32(((i as f32) * 0.07).cos() * 0.4))
            .collect();

        let mut expected = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    acc += x_bf16[r * k + kk].to_f32() * w_bf16[c * k + kk].to_f32();
                }
                expected[r * n + c] = acc;
            }
        }

        let x_buf = ctx.buffer_from_slice(&x_bf16)?;
        for (prec, tol) in [
            (Precision::Bf16, 5e-2_f32),
            (Precision::Q8, 8e-2_f32),
            (Precision::Q4, 0.25_f32),
        ] {
            let w_src = ctx.buffer_from_slice(&w_bf16)?;
            let w_mat = WeightMatrix::from_bf16_buffer(&ctx, w_src, n, k, prec)?;
            let y_buf = ctx.alloc_buffer(m * n * 2, StorageMode::Shared)?;

            let mut batch = ctx.begin_batch()?;
            ops::linear_weight(&ctx, &mut batch, x_buf.view(), &w_mat, y_buf.view(), m)?;
            batch.commit_and_wait()?;

            let got = read_bf16_vec(&y_buf, m * n)?;
            let max_err = got
                .iter()
                .zip(&expected)
                .map(|(g, &e)| (g.to_f32() - e).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_err < tol, "prec={prec:?} max_err={max_err} tol={tol}");
        }
        Ok(())
    }

    #[test]
    fn e2e_unlimited_svg_metal_window_partition_roundtrip_and_argmax() -> TestResult {
        let ctx = MetalContext::new()?;

        // Window partition -> unpartition must be an exact identity on [H=6, W=6, C=8] with ws=4
        // (hp=8, wp=8).
        let (h, w, hp, wp, ws, c) = (6usize, 6usize, 8usize, 8usize, 4usize, 8usize);
        let input: Vec<bf16> = (0..(h * w * c))
            .map(|i| bf16::from_f32((i as f32) * 0.03 - 1.0))
            .collect();
        let x_buf = ctx.buffer_from_slice(&input)?;
        let win_buf = ctx.alloc_buffer(hp * wp * c * 2, StorageMode::Shared)?;
        let out_buf = ctx.alloc_buffer(h * w * c * 2, StorageMode::Shared)?;

        // Argmax over 1024 BF16 logits with unique peak at index 731.
        let vocab = 1024usize;
        let mut logits = vec![bf16::from_f32(-2.0); vocab];
        logits[731] = bf16::from_f32(9.5);
        let logits_buf = ctx.buffer_from_slice(&logits)?;
        let blk_vals = ctx.alloc_buffer(256 * 4, StorageMode::Shared)?;
        let blk_ids = ctx.alloc_buffer(256 * 4, StorageMode::Shared)?;
        let out_tok = ctx.alloc_buffer(4, StorageMode::Shared)?;

        let mut batch = ctx.begin_batch()?;
        ops::window_partition_bf16(
            &ctx,
            &mut batch,
            x_buf.view(),
            win_buf.view(),
            h,
            w,
            hp,
            wp,
            ws,
            c,
        )?;
        ops::window_unpartition_bf16(
            &ctx,
            &mut batch,
            win_buf.view(),
            out_buf.view(),
            h,
            w,
            hp,
            wp,
            ws,
            c,
        )?;
        ops::argmax_bf16(
            &ctx,
            &mut batch,
            logits_buf.view(),
            blk_vals.view(),
            blk_ids.view(),
            out_tok.view(),
            vocab,
        )?;
        batch.commit_and_wait()?;

        let roundtrip = read_bf16_vec(&out_buf, h * w * c)?;
        assert_eq!(roundtrip, input);
        let winner: u32 = out_tok.read_scalar(0)?;
        assert_eq!(winner, 731);
        Ok(())
    }
}
