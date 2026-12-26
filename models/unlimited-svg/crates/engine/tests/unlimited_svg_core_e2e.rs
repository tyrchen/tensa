//! Orthogonal end-to-end integration tests for `unlimited-svg-core` (`clade:VP-50`, Domain D36).
//!
//! Covers domain constants, `Precision` / `TraceOptions` / `TraceMetrics` / `StreamEvent` serde &
//! validation contracts, `CoreError` formatting & conversions, WebP / GIF / grayscale / 16-bit
//! image preprocessing, extreme aspect-ratio clamping, exact-size no-resize fast path, asymmetric
//! zero-dimension rejections, 256-level CHW monotonicity, SVG extraction edge cases (XML
//! declarations, tabs/CRLF, case sensitivity, inverted tags), and XML namespaces / comments /
//! CDATA / deep nesting analysis.

#![forbid(unsafe_code)]

use std::io::Cursor;

use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, LumaA, Rgb, RgbImage, Rgba};
use tensa_unlimited_svg::core::{
    CANVAS_SIZE, CoreError, DEFAULT_MODEL_REPO, Precision, StreamEvent, SvgStats, TraceMetrics,
    TraceOptions, TraceResult, extract_and_validate_svg, extract_svg,
    preprocess::{
        flatten_alpha_onto_white, pad_to_canvas, preprocess_bytes, preprocess_dynamic_image,
        rgb_to_normalized_chw,
    },
    validate_and_analyze_svg,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn encode_format(
    img: &DynamicImage,
    fmt: ImageFormat,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut cur = Cursor::new(Vec::new());
    img.write_to(&mut cur, fmt)?;
    Ok(cur.into_inner())
}

#[test]
fn e2e_core_constants_precision_default_and_serde_roundtrip() -> TestResult {
    assert_eq!(DEFAULT_MODEL_REPO, "baidu/Unlimited-SVG");
    assert_eq!(CANVAS_SIZE, 2048);
    assert_eq!(Precision::default(), Precision::Bf16);

    // Whitespace-padded and mixed-case labels.
    assert_eq!(Precision::parse_label("  Q8 \n"), Some(Precision::Q8));
    assert_eq!(Precision::parse_label("\t4BIT "), Some(Precision::Q4));
    assert_eq!(Precision::parse_label("  Bf16"), Some(Precision::Bf16));
    assert_eq!(Precision::parse_label(""), None);

    for (prec, expected_json) in [
        (Precision::Bf16, "\"bf16\""),
        (Precision::Q8, "\"q8\""),
        (Precision::Q4, "\"q4\""),
    ] {
        let json = serde_json::to_string(&prec)?;
        assert_eq!(json, expected_json);
        let back: Precision = serde_json::from_str(&json)?;
        assert_eq!(back, prec);
    }
    assert!(serde_json::from_str::<Precision>("\"int2\"").is_err());
    Ok(())
}

#[test]
fn e2e_core_trace_options_serde_roundtrip_and_non_finite_rejections() -> TestResult {
    let mut opt = TraceOptions::default();
    opt.max_new_tokens = 2048;
    opt.temperature = 0.45;
    opt.top_p = 0.85;
    opt.seed = Some(1337);
    opt.stop_on_svg_close = false;
    opt.validate()?;

    let json = serde_json::to_string(&opt)?;
    let back: TraceOptions = serde_json::from_str(&json)?;
    assert_eq!(back.max_new_tokens, 2048);
    assert!((back.temperature - 0.45).abs() < 1e-6);
    assert!((back.top_p - 0.85).abs() < 1e-6);
    assert_eq!(back.seed, Some(1337));
    assert!(!back.stop_on_svg_close);

    for bad_t in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
        let mut bad = TraceOptions::default();
        bad.temperature = bad_t;
        assert!(matches!(
            bad.validate(),
            Err(CoreError::InvalidParameter(_))
        ));
    }
    for bad_p in [f32::NEG_INFINITY, f32::NAN, -0.5] {
        let mut bad = TraceOptions::default();
        bad.top_p = bad_p;
        assert!(matches!(
            bad.validate(),
            Err(CoreError::InvalidParameter(_))
        ));
    }
    Ok(())
}

#[test]
fn e2e_core_error_display_and_io_conversion() {
    let io_err: CoreError =
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied").into();
    assert!(io_err.to_string().contains("denied"));

    let variants = [
        CoreError::InvalidImageDimensions {
            width: 0,
            height: 8,
        },
        CoreError::IncompleteSvg,
        CoreError::InvalidSvgXml("unexpected eof".to_owned()),
        CoreError::InvalidParameter("top_p out of range".to_owned()),
    ];
    for err in &variants {
        assert!(!err.to_string().is_empty());
        assert!(!format!("{err:?}").is_empty());
    }
}

#[test]
fn e2e_core_preprocess_webp_and_gif_formats_bytes() -> TestResult {
    let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(40, 24, Rgb([180, 90, 45])));

    let webp_bytes = encode_format(&img, ImageFormat::WebP)?;
    let gif_bytes = encode_format(&img, ImageFormat::Gif)?;

    let pre_webp = preprocess_bytes(&webp_bytes)?;
    let pre_gif = preprocess_bytes(&gif_bytes)?;

    for pre in [&pre_webp, &pre_gif] {
        assert_eq!(pre.orig_size, (40, 24));
        assert_eq!(pre.canvas_size, CANVAS_SIZE);
        assert_eq!(
            pre.chw_f32.len(),
            3 * (CANVAS_SIZE as usize) * (CANVAS_SIZE as usize)
        );
        assert!(
            pre.chw_f32
                .iter()
                .all(|&v| v.is_finite() && (-1.001..=1.001).contains(&v))
        );
    }
    Ok(())
}

#[test]
fn e2e_core_preprocess_grayscale_luma8_and_luma_alpha8() -> TestResult {
    // Opaque Luma8 grayscale: R == G == B.
    let luma = ImageBuffer::from_pixel(16, 16, Luma([80u8]));
    let flat_luma = flatten_alpha_onto_white(&DynamicImage::ImageLuma8(luma));
    assert_eq!(flat_luma.get_pixel(5, 5).0, [80, 80, 80]);

    // LumaA8 with transparent, opaque, and 50% alpha pixels.
    let mut lumaa = ImageBuffer::new(3, 1);
    lumaa.put_pixel(0, 0, LumaA([40, 0]));
    lumaa.put_pixel(1, 0, LumaA([80, 255]));
    lumaa.put_pixel(2, 0, LumaA([0, 128]));
    let flat_la = flatten_alpha_onto_white(&DynamicImage::ImageLumaA8(lumaa));
    assert_eq!(flat_la.get_pixel(0, 0).0, [255, 255, 255]);
    assert_eq!(flat_la.get_pixel(1, 0).0, [80, 80, 80]);
    let expected_mid = ((255u32 * 127 + 127) / 255) as u8;
    assert_eq!(
        flat_la.get_pixel(2, 0).0,
        [expected_mid, expected_mid, expected_mid]
    );
    Ok(())
}

#[test]
fn e2e_core_preprocess_16bit_rgb16_and_rgba16_images() -> TestResult {
    let rgb16: ImageBuffer<Rgb<u16>, Vec<u16>> =
        ImageBuffer::from_pixel(8, 8, Rgb([65535, 0, 32768]));
    let pre_rgb16 = preprocess_dynamic_image(&DynamicImage::ImageRgb16(rgb16))?;
    assert_eq!(pre_rgb16.orig_size, (8, 8));
    let plane = (CANVAS_SIZE as usize) * (CANVAS_SIZE as usize);
    let center = (CANVAS_SIZE as usize / 2) * (CANVAS_SIZE as usize) + (CANVAS_SIZE as usize / 2);
    assert!(pre_rgb16.chw_f32[center] > 0.95);
    assert!(pre_rgb16.chw_f32[plane + center] < -0.95);

    // Fully transparent RGBA16 must flatten to pure white (+1.0 across all 3 channels).
    let rgba16: ImageBuffer<Rgba<u16>, Vec<u16>> =
        ImageBuffer::from_pixel(8, 8, Rgba([0, 0, 0, 0]));
    let pre_rgba16 = preprocess_dynamic_image(&DynamicImage::ImageRgba16(rgba16))?;
    assert!(pre_rgba16.chw_f32[center] > 0.99);
    assert!(pre_rgba16.chw_f32[plane + center] > 0.99);
    assert!(pre_rgba16.chw_f32[2 * plane + center] > 0.99);
    Ok(())
}

#[test]
fn e2e_core_preprocess_1x1_and_extreme_aspect_ratio_clamping() -> TestResult {
    let tiny = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([0, 255, 0])));
    let pre = preprocess_dynamic_image(&tiny)?;
    assert_eq!(pre.orig_size, (1, 1));
    assert_eq!(pre.canvas_size, CANVAS_SIZE);

    // Extreme 1000x1 landscape and 1x1000 portrait on 64x64 canvas must clamp thin dim to >= 1.
    let strip_h = RgbImage::from_pixel(1000, 1, Rgb([255, 0, 0]));
    let pad_h = pad_to_canvas(&strip_h, 64);
    assert_eq!(pad_h.dimensions(), (64, 64));
    assert_eq!(pad_h.get_pixel(32, 0).0, [127, 127, 127]);
    assert_eq!(pad_h.get_pixel(32, 63).0, [127, 127, 127]);
    // Center row (y = 31) holds the clamped 1px-tall red strip.
    assert_eq!(pad_h.get_pixel(32, 31).0, [255, 0, 0]);

    let strip_v = RgbImage::from_pixel(1, 1000, Rgb([0, 0, 255]));
    let pad_v = pad_to_canvas(&strip_v, 64);
    assert_eq!(pad_v.get_pixel(0, 32).0, [127, 127, 127]);
    assert_eq!(pad_v.get_pixel(63, 32).0, [127, 127, 127]);
    assert_eq!(pad_v.get_pixel(31, 32).0, [0, 0, 255]);
    Ok(())
}

#[test]
fn e2e_core_pad_to_canvas_exact_size_no_resize_fastpath() {
    // Checkerboard at exact canvas dimensions must be copied bit-identically with zero resampling.
    let mut checker = RgbImage::new(32, 32);
    for y in 0..32 {
        for x in 0..32 {
            let px = if (x + y) % 2 == 0 {
                Rgb([0, 0, 0])
            } else {
                Rgb([255, 255, 255])
            };
            checker.put_pixel(x, y, px);
        }
    }
    let padded = pad_to_canvas(&checker, 32);
    assert_eq!(padded.as_raw(), checker.as_raw());
}

#[test]
fn e2e_core_preprocess_asymmetric_zero_dimension_rejections() {
    let zero_w = DynamicImage::ImageRgb8(RgbImage::new(0, 16));
    assert!(matches!(
        preprocess_dynamic_image(&zero_w),
        Err(CoreError::InvalidImageDimensions {
            width: 0,
            height: 16
        })
    ));

    let zero_h = DynamicImage::ImageRgb8(RgbImage::new(16, 0));
    assert!(matches!(
        preprocess_dynamic_image(&zero_h),
        Err(CoreError::InvalidImageDimensions {
            width: 16,
            height: 0
        })
    ));
}

#[test]
fn e2e_core_rgb_to_normalized_chw_monotonicity_across_all_256_levels() {
    let mut grad = RgbImage::new(256, 1);
    for x in 0..256u32 {
        let v = x as u8;
        grad.put_pixel(x, 0, Rgb([v, 255 - v, v / 2]));
    }
    let chw = rgb_to_normalized_chw(&grad);
    assert_eq!(chw.len(), 3 * 256);

    let r = &chw[0..256];
    let g = &chw[256..512];
    let b = &chw[512..768];

    assert!((r[0] - (-1.0)).abs() < 1e-6);
    assert!((r[255] - 1.0).abs() < 1e-6);
    assert!(r.windows(2).all(|w| w[1] > w[0]));
    assert!(g.windows(2).all(|w| w[1] < w[0]));
    for i in 0..256 {
        assert!((r[i] + g[i]).abs() < 1e-5);
        assert!(b[i] >= -1.0 && b[i] <= 0.01);
    }
}

#[test]
fn e2e_core_extract_svg_xml_declaration_crlf_tab_and_self_closing_boundary() -> TestResult {
    let raw_xml_decl = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n<svg\r\n\twidth=\"10\" \
                        height=\"20\"><rect/></svg>";
    let extracted = extract_svg(raw_xml_decl)?;
    assert_eq!(
        extracted,
        "<svg\r\n\twidth=\"10\" height=\"20\"><rect/></svg>"
    );
    let stats = validate_and_analyze_svg(&extracted)?;
    assert_eq!(stats.width.as_deref(), Some("10"));
    assert_eq!(stats.height.as_deref(), Some("20"));
    assert_eq!(stats.total_elements, 2);

    // Self-closing `<svg/>` without explicit `</svg>` is treated as incomplete by extract_svg.
    assert!(matches!(
        extract_svg("<svg/>"),
        Err(CoreError::IncompleteSvg)
    ));
    Ok(())
}

#[test]
fn e2e_core_extract_svg_case_sensitivity_hyphen_collision_and_inverted_tags() {
    // Case-sensitive lowercase `<svg` match.
    assert!(matches!(
        extract_svg("<SVG></SVG>"),
        Err(CoreError::IncompleteSvg)
    ));
    // Hyphenated tag `<svg-icon>` fails word-boundary check.
    assert!(matches!(
        extract_svg("<svg-icon></svg-icon>"),
        Err(CoreError::IncompleteSvg)
    ));
    // Closing tag appearing BEFORE opening tag has no closing tag after `<svg`.
    assert!(matches!(
        extract_svg("</svg><svg><rect/>"),
        Err(CoreError::IncompleteSvg)
    ));
}

#[test]
fn e2e_core_validate_svg_namespaces_comments_and_cdata_excluded_from_counts() -> TestResult {
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 100 100">
        <!-- header comment should not count as an element -->
        <defs>
            <style><![CDATA[.cls { fill: #ff0000; }]]></style>
            <circle id="dot" cx="50" cy="50" r="10"/>
        </defs>
        <use xlink:href="#dot" class="cls"/>
    </svg>"##;
    let (_, stats) = extract_and_validate_svg(svg)?;
    // Elements: svg, defs, style, circle, use => 5 total.
    assert_eq!(stats.total_elements, 5);
    let sum_counts: usize = stats.tag_counts.values().sum();
    assert_eq!(sum_counts, stats.total_elements);
    assert_eq!(stats.tag_counts.get("style"), Some(&1));
    assert_eq!(stats.tag_counts.get("use"), Some(&1));
    assert_eq!(stats.tag_counts.get("circle"), Some(&1));
    Ok(())
}

#[test]
fn e2e_core_validate_svg_deeply_nested_groups_and_partial_attrs() -> TestResult {
    let depth = 32usize;
    let mut svg = String::from("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"512\">");
    for i in 0..depth {
        svg.push_str(&format!("<g id=\"g{i}\">"));
    }
    svg.push_str("<ellipse cx=\"10\" cy=\"10\" rx=\"5\" ry=\"3\"/>");
    svg.push_str("<line x1=\"0\" y1=\"0\" x2=\"10\" y2=\"10\"/>");
    svg.push_str("<polyline points=\"0,0 5,5 10,0\"/>");
    for _ in 0..depth {
        svg.push_str("</g>");
    }
    svg.push_str("</svg>");

    let stats = validate_and_analyze_svg(&svg)?;
    assert_eq!(stats.tag_counts.get("g"), Some(&depth));
    assert_eq!(stats.tag_counts.get("ellipse"), Some(&1));
    assert_eq!(stats.tag_counts.get("line"), Some(&1));
    assert_eq!(stats.tag_counts.get("polyline"), Some(&1));
    assert_eq!(stats.total_elements, 1 + depth + 3);
    assert_eq!(stats.width.as_deref(), Some("512"));
    assert!(stats.height.is_none());
    assert!(stats.view_box.is_none());
    Ok(())
}

#[test]
fn e2e_core_trace_metrics_default_and_stream_event_full_serde_roundtrip() -> TestResult {
    let def = TraceMetrics::default();
    assert_eq!(def.output_tokens, 0);
    assert_eq!(def.total_ms, 0.0);
    assert_eq!(def.precision, Precision::Bf16);

    let (_, stats) = extract_and_validate_svg("<svg width=\"32\"><rect/></svg>")?;
    let stats_rt: SvgStats = serde_json::from_str(&serde_json::to_string(&stats)?)?;
    assert_eq!(stats_rt, stats);

    let events = [
        StreamEvent::VisionComplete {
            preprocess_ms: 4.5,
            vision_ms: 52.0,
            prefill_ms: 19.25,
        },
        StreamEvent::Token {
            text: "<rect/>".to_owned(),
            tokens_generated: 12,
            tokens_per_sec: 480.0,
        },
        StreamEvent::Done {
            result: Box::new(TraceResult::new(
                Some("<svg width=\"32\"><rect/></svg>".to_owned()),
                "<svg width=\"32\"><rect/></svg>".to_owned(),
                Some(stats),
                (32, 32),
                TraceMetrics::new(4.5, 52.0, 19.25, 25.0, 100.75, 12, 480.0, Precision::Q4),
            )),
        },
    ];

    for ev in events {
        let json = serde_json::to_string(&ev)?;
        let decoded: StreamEvent = serde_json::from_str(&json)?;
        match decoded {
            StreamEvent::VisionComplete { vision_ms, .. } => {
                assert!((vision_ms - 52.0).abs() < 1e-6)
            }
            StreamEvent::Token {
                tokens_generated, ..
            } => assert_eq!(tokens_generated, 12),
            StreamEvent::Done { result } => {
                assert_eq!(result.metrics.precision, Precision::Q4);
                assert_eq!(result.input_dimensions, (32, 32));
            }
            _ => return Err("unexpected StreamEvent variant".into()),
        }
    }
    Ok(())
}
