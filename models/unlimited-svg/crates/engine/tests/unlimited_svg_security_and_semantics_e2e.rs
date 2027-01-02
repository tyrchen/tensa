//! Orthogonal adversarial SVG security, canonicalization/path-grammar semantics, and GPU
//! lifecycle E2E test suite for `unlimited-svg` (`clade:VP-50`, Domain D55).

#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

mod common;

use common::{
    TestResult, assert_preprocessed_canvas, assert_trace_options_roundtrip,
    svg::{
        canonicalize_svg, detect_use_graph_bombs, nested_groups_svg, scan_svg_active_content,
        scan_svg_coordinate_anomalies, tokenize_svg_path_d,
    },
    write_stub_model_dir,
};
use image::{DynamicImage, GrayAlphaImage, GrayImage, ImageBuffer, Luma, LumaA, Rgb, Rgba};
use rand::Rng as _;
use tempfile::tempdir;
use tensa_unlimited_svg::{
    core::{
        CoreError,
        preprocess::{
            flatten_alpha_onto_white, pad_to_canvas, preprocess_dynamic_image,
            rgb_to_normalized_chw,
        },
    },
    engine::{
        EngineConfig, EngineError, Precision, SvgEngine, TraceOptions,
        bicubic::{f32_to_bf16_vec, interpolate_1d_linear, interpolate_2d_bicubic_hwc},
        extract_and_validate_svg, extract_svg,
        hub::{ModelFiles, resolve_local_only},
        llm::make_rng,
        preprocess_file, validate_and_analyze_svg,
    },
};

// ============================================================================
// 1. Cross-Platform CPU Adversarial Security & Semantics Tests (17 tests)
// ============================================================================

#[test]
fn e2e_security_xml_xxe_doctype_and_external_entity_rejected() {
    let xxe_file = r#"<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><svg>&xxe;</svg>"#;
    let xxe_http = r#"<!DOCTYPE svg SYSTEM "http://evil.invalid/xxe.dtd"><svg><rect/></svg>"#;
    let xxe_param = r#"<!DOCTYPE svg [<!ENTITY % pe SYSTEM "file:///etc/hosts"> %pe;]><svg/>"#;

    for payload in [xxe_file, xxe_http, xxe_param] {
        assert!(matches!(
            validate_and_analyze_svg(payload),
            Err(CoreError::InvalidSvgXml(_))
        ));
    }
    assert!(matches!(
        extract_and_validate_svg(xxe_file),
        Err(CoreError::InvalidSvgXml(_))
    ));
}

#[test]
fn e2e_security_billion_laughs_entity_expansion_bomb_rejected() {
    let bomb = r#"<!DOCTYPE svg [
        <!ENTITY lol "lol">
        <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
        <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
        <!ENTITY lol4 "&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;">
        <!ENTITY lol5 "&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;">
    ]><svg><text>&lol5;</text></svg>"#;

    let t0 = std::time::Instant::now();
    assert!(matches!(
        validate_and_analyze_svg(bomb),
        Err(CoreError::InvalidSvgXml(_))
    ));
    assert!(matches!(
        extract_and_validate_svg(bomb),
        Err(CoreError::InvalidSvgXml(_))
    ));
    assert!(t0.elapsed().as_millis() < 200);
}

#[test]
fn e2e_security_script_foreignobject_and_event_handler_detection_matrix() -> TestResult {
    for (label, svg) in [
        (
            "script",
            r#"<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>"#,
        ),
        (
            "uppercase-script",
            r#"<svg xmlns="http://www.w3.org/2000/svg"><SCRIPT>alert(1)</SCRIPT></svg>"#,
        ),
        (
            "onload-root",
            r#"<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><rect/></svg>"#,
        ),
        (
            "onerror-onmouseover",
            r#"<svg xmlns="http://www.w3.org/2000/svg"><rect onerror="x()" onmouseover="y()"/></svg>"#,
        ),
        (
            "foreignObject-iframe",
            r#"<svg xmlns="http://www.w3.org/2000/svg"><foreignObject><body xmlns="http://www.w3.org/1999/xhtml"><iframe src="https://evil.invalid"/></body></foreignObject></svg>"#,
        ),
        (
            "javascript-href",
            r#"<svg xmlns="http://www.w3.org/2000/svg"><a href="javascript:alert(1)"><rect/></a></svg>"#,
        ),
        (
            "mixed-case-ws-javascript-xlink",
            r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"><a xlink:href="  JaVaScRiPt:alert(1)"><rect/></a></svg>"#,
        ),
        (
            "data-text-html",
            r#"<svg xmlns="http://www.w3.org/2000/svg"><image href="data:text/html,&lt;script&gt;alert(1)&lt;/script&gt;"/></svg>"#,
        ),
        (
            "animate-javascript-href",
            r#"<svg xmlns="http://www.w3.org/2000/svg"><a><animate attributeName="href" values="javascript:alert(1)"/></a></svg>"#,
        ),
    ] {
        let (extracted, _) = extract_and_validate_svg(svg)?;
        assert!(
            !scan_svg_active_content(&extracted)?.is_empty(),
            "missed '{label}'"
        );
    }

    let clean = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><path d="M0 0 L256 256" stroke="#112233"/></svg>"##;
    assert!(scan_svg_active_content(clean)?.is_empty());
    Ok(())
}

#[test]
fn e2e_security_recursive_use_cycle_and_exponential_dag_bomb_detection() -> TestResult {
    let self_cycle = r##"<svg xmlns="http://www.w3.org/2000/svg"><defs><g id="a"><use href="#a"/></g></defs><use href="#a"/></svg>"##;
    assert!(detect_use_graph_bombs(&extract_and_validate_svg(self_cycle)?.0, 1024)?.0);

    let mutual_cycle = r##"<svg xmlns="http://www.w3.org/2000/svg"><defs><g id="a"><use href="#b"/></g><g id="b"><use href="#a"/></g></defs></svg>"##;
    assert!(detect_use_graph_bombs(mutual_cycle, 1024)?.0);

    let mut defs = String::from("<g id=\"n0\"><rect width=\"1\" height=\"1\"/></g>");
    for i in 1..=12 {
        defs.push_str(&format!(
            "<g id=\"n{i}\"><use href=\"#n{}\"/><use href=\"#n{}\"/></g>",
            i - 1,
            i - 1
        ));
    }
    let fanout = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\"><defs>{defs}</defs><use href=\"#n12\"/></svg>"
    );
    assert!(extract_and_validate_svg(&fanout)?.1.total_elements < 64);
    assert_eq!(detect_use_graph_bombs(&fanout, 1024)?, (false, true));
    Ok(())
}

#[test]
fn e2e_security_malformed_xml_unclosed_duplicate_attrs_and_nul_bytes() {
    for payload in [
        "<svg><path d=\"M0 0\"",
        "<svg><!-- unclosed comment </svg>",
        "<svg><g><rect/></g></g></svg>",
        "<svg><rect x=\"1\" x=\"2\"/></svg>",
        "<svg>\0<rect/></svg>",
        "<svg><text>1 < 2</text></svg>",
        "<svg><text>&#x0;</text></svg>",
        "<svg><![CDATA[unclosed</svg>",
        "<svg viewBox=\"0 0 10 10\"><rect width='10\"/></svg>",
    ] {
        assert!(
            extract_and_validate_svg(payload).is_err(),
            "must reject {payload:?}"
        );
    }
}

#[test]
fn e2e_security_oversized_and_non_finite_coordinates_detection() -> TestResult {
    for payload in [
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1e30 1e30"><rect x="0" y="0" width="1e30" height="10"/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><circle cx="NaN" cy="10" r="5"/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><rect x="Infinity" y="-Infinity" width="10" height="10"/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><path d="M 0 0 L 1e308 -1e308 Z"/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><path d="M NaN Inf L 10 10"/></svg>"#,
    ] {
        let (svg, _) = extract_and_validate_svg(payload)?;
        assert!(!scan_svg_coordinate_anomalies(&svg, 1e6)?.is_empty());
    }
    let safe = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"><rect x="10" y="20" width="100" height="200"/><path d="M 0 0 L 2048 2048 Z"/></svg>"#;
    assert!(scan_svg_coordinate_anomalies(safe, 1e6)?.is_empty());
    Ok(())
}

#[test]
fn e2e_security_deeply_nested_groups_256_and_512_levels_bounded() {
    for depth in [256usize, 512usize] {
        let svg = nested_groups_svg(depth, "", "<rect width=\"1\" height=\"1\"/>", false);
        let t0 = std::time::Instant::now();
        let res = extract_and_validate_svg(&svg);
        assert!(t0.elapsed().as_millis() < 500);
        if let Ok((_, stats)) = res {
            assert_eq!(stats.tag_counts.get("g"), Some(&depth));
            assert_eq!(stats.total_elements, depth + 2);
        }
    }
}

#[test]
fn e2e_security_cwe22_file_paths_in_preprocess_and_model_resolution() -> TestResult {
    let dir = tempdir()?;
    assert!(preprocess_file(&dir.path().join("../../../etc/no_such_image.png")).is_err());
    assert!(preprocess_file(&dir.path().join("logo\0.png")).is_err());
    assert!(preprocess_file(dir.path()).is_err());

    let bad_dir = dir.path().join("../../../../etc/no_such_svg_model");
    assert!(ModelFiles::from_dir(&bad_dir).is_err());
    assert!(resolve_local_only(Some("../../../etc/no_such_svg_model")).is_err());
    assert!(resolve_local_only(Some("model\0evil")).is_err());
    assert!(SvgEngine::from_dir(&bad_dir, Precision::Bf16, 1024).is_err());
    Ok(())
}

#[test]
fn e2e_svg_canonicalization_strict_idempotence_and_viewbox_preservation() -> TestResult {
    let messy = r##"  prefix noise
    <svg   height="512"   xmlns="http://www.w3.org/2000/svg"
           viewBox="0   0   512   512"   width="512"  >
      <g   id="layer1"   opacity="0.9" >
        <rect  y="10"  x="20"  height="100"  width="200"  fill="#112233" ></rect>
        <path  fill="#ff00aa"  d="M 0   0  L 100 100  Z"  />
        <text x="5" y="15">  Hello &amp; World  </text>
      </g>
    </svg> trailing "##;

    let (extracted, stats_raw) = extract_and_validate_svg(messy)?;
    let canon1 = canonicalize_svg(&extracted)?;
    assert_eq!(
        canon1,
        canonicalize_svg(&canon1)?,
        "canonicalization is not idempotent"
    );

    let stats_canon = validate_and_analyze_svg(&canon1)?;
    assert_eq!(
        (stats_canon.total_elements, stats_canon.tag_counts),
        (stats_raw.total_elements, stats_raw.tag_counts)
    );
    assert_eq!(stats_canon.view_box.as_deref(), Some("0 0 512 512"));
    assert_eq!(
        (stats_canon.width.as_deref(), stats_canon.height.as_deref()),
        (Some("512"), Some("512"))
    );
    Ok(())
}

#[test]
fn e2e_svg_full_path_command_grammar_roundtrip_m_l_h_v_c_s_q_t_a_z() -> TestResult {
    let d_all = "M 10 20 L 30 40 H 50 V 60 C 10 20 30 40 50 60 S 70 80 90 100 Q 110 120 130 140 T \
                 150 160 A 25 25 0 0 1 180 190 Z m -5-10 l 1.5e-2,-2.5 h 3 v -4 c 1 2 3 4 5 6 s 7 \
                 8 9 10 q 11 12 13 14 t 15 16 a 10 20 45 1 0 30 40 z";
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 256 256\"><path \
         d=\"{d_all}\"/></svg>"
    );
    let (extracted, stats) = extract_and_validate_svg(&svg)?;
    assert_eq!(stats.tag_counts.get("path"), Some(&1));

    let doc = roxmltree::Document::parse(&extracted)?;
    let parsed_d = doc
        .descendants()
        .find(|n| n.tag_name().name() == "path")
        .and_then(|n| n.attribute("d"))
        .ok_or("missing path d")?;
    let tokens = tokenize_svg_path_d(parsed_d);
    let cmd_chars: Vec<char> = tokens.iter().map(|(c, _)| *c).collect();
    assert_eq!(
        cmd_chars,
        "MLHVCSQTAZmlhvcsqtaz".chars().collect::<Vec<_>>()
    );
    assert_eq!(
        (
            &tokens[0].1,
            tokens[4].1.len(),
            tokens[8].1.len(),
            tokens[9].1.is_empty()
        ),
        (&vec![10.0, 20.0], 6, 7, true)
    );
    assert_eq!(
        (
            &tokens[10].1,
            tokens[11].1[1],
            tokens[18].1.len(),
            tokens[19].1.is_empty()
        ),
        (&vec![-5.0, -10.0], -2.5, 7, true)
    );
    assert!((tokens[11].1[0] - 0.015).abs() < 1e-9);

    let rebuilt: String = tokens
        .iter()
        .map(|(c, args)| {
            if args.is_empty() {
                c.to_string()
            } else {
                format!(
                    "{c} {}",
                    args.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(" ")
                )
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(tokenize_svg_path_d(&rebuilt), tokens);
    Ok(())
}

#[test]
fn e2e_svg_degenerate_zero_area_and_empty_path_handling() -> TestResult {
    let degen = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 0 0"><rect x="0" y="0" width="0" height="0"/><circle cx="0" cy="0" r="0"/><line x1="5" y1="5" x2="5" y2="5"/><path d=""/><polygon points=""/></svg>"#;
    let (svg, stats) = extract_and_validate_svg(degen)?;
    assert_eq!(
        (stats.view_box.as_deref(), stats.total_elements),
        (Some("0 0 0 0"), 6)
    );
    assert!(tokenize_svg_path_d("").is_empty());
    assert_eq!(
        canonicalize_svg(&svg)?,
        canonicalize_svg(&canonicalize_svg(&svg)?)?
    );
    assert_eq!(validate_and_analyze_svg("<svg/>")?.total_elements, 1);
    assert!(matches!(
        extract_svg("<svg/>"),
        Err(CoreError::IncompleteSvg)
    ));
    Ok(())
}

#[test]
fn e2e_svg_extraction_adversarial_prefix_suffix_and_word_boundaries() -> TestResult {
    for bad in [
        "<SVG><rect/></SVG>",
        "<svg-icon><rect/></svg>",
        "<svg2><rect/></svg>",
    ] {
        assert!(matches!(extract_svg(bad), Err(CoreError::IncompleteSvg)));
    }
    let raw = "```html\n<svg\twidth=\"10\"><rect/></svg>\n```\n<script>evil()</script>";
    let (svg, stats) = extract_and_validate_svg(raw)?;
    assert_eq!(
        (svg.as_str(), stats.total_elements),
        ("<svg\twidth=\"10\"><rect/></svg>", 2)
    );
    assert!(scan_svg_active_content(&svg)?.is_empty());
    Ok(())
}

#[test]
fn e2e_preprocess_extreme_aspect_ratios_and_color_types() -> TestResult {
    let all_cases = [
        DynamicImage::ImageRgb8(ImageBuffer::from_pixel(1, 1, Rgb([255u8, 0, 128]))),
        DynamicImage::ImageRgb8(ImageBuffer::from_pixel(256, 1, Rgb([0u8, 255, 0]))),
        DynamicImage::ImageRgb8(ImageBuffer::from_pixel(1, 256, Rgb([0u8, 0, 255]))),
        DynamicImage::ImageLuma8(GrayImage::from_pixel(16, 16, Luma([200u8]))),
        DynamicImage::ImageLumaA8(GrayAlphaImage::from_pixel(16, 16, LumaA([100u8, 128]))),
        DynamicImage::ImageRgb16(ImageBuffer::from_pixel(8, 8, Rgb([65535u16, 0, 32768]))),
        DynamicImage::ImageRgba16(ImageBuffer::from_pixel(8, 8, Rgba([0u16, 65535, 0, 32768]))),
    ];
    for img in &all_cases {
        let flat = flatten_alpha_onto_white(img);
        assert_eq!(flat.dimensions(), (img.width(), img.height()));
        let padded = pad_to_canvas(&flat, 128);
        assert_eq!(padded.dimensions(), (128, 128));
        let chw = rgb_to_normalized_chw(&padded);
        assert_eq!(chw.len(), 3 * 128 * 128);
        assert!(
            chw.iter()
                .all(|&v| v.is_finite() && (-1.001..=1.001).contains(&v))
        );
    }
    assert_preprocessed_canvas(&preprocess_dynamic_image(&all_cases[0])?, (1, 1));
    Ok(())
}

#[test]
fn e2e_bicubic_2d_linearity_channel_isolation_and_prime_grid() {
    let (sh, sw, dh, dw, c) = (7usize, 11usize, 13usize, 5usize, 4usize);
    let x: Vec<f32> = (0..(sh * sw * c))
        .map(|i| ((i as f32) * 0.13).sin() * 2.0)
        .collect();
    let y: Vec<f32> = (0..(sh * sw * c))
        .map(|i| ((i as f32) * 0.29).cos() * 1.5)
        .collect();
    let (a, b) = (1.75_f32, -0.6_f32);
    let comb: Vec<f32> = x.iter().zip(&y).map(|(&u, &v)| a * u + b * v).collect();

    let (ix, iy, ic) = (
        interpolate_2d_bicubic_hwc(&x, sh, sw, dh, dw, c),
        interpolate_2d_bicubic_hwc(&y, sh, sw, dh, dw, c),
        interpolate_2d_bicubic_hwc(&comb, sh, sw, dh, dw, c),
    );
    assert_eq!(ic.len(), dh * dw * c);
    for i in 0..ic.len() {
        assert!(ic[i].is_finite() && (ic[i] - (a * ix[i] + b * iy[i])).abs() < 1e-4);
    }

    let mut x_mod = x;
    for px in 0..(sh * sw) {
        x_mod[px * c + 1] = 99.0;
    }
    let ix_mod = interpolate_2d_bicubic_hwc(&x_mod, sh, sw, dh, dw, c);
    for px in 0..(dh * dw) {
        assert_eq!(
            [ix_mod[px * c], ix_mod[px * c + 2], ix_mod[px * c + 3]],
            [ix[px * c], ix[px * c + 2], ix[px * c + 3]]
        );
    }
}

#[test]
fn e2e_linear_1d_downsampling_bounds_and_bf16_special_values() {
    let (src_len, dst_len, c) = (32usize, 7usize, 3usize);
    let src: Vec<f32> = (0..(src_len * c))
        .map(|i| ((i % c) as f32) * 10.0 + ((i / c) as f32) * 0.25)
        .collect();
    let down = interpolate_1d_linear(&src, src_len, dst_len, c);
    assert_eq!(down.len(), dst_len * c);
    for ch in 0..c {
        let (lo, hi) = ((ch as f32) * 10.0, (ch as f32) * 10.0 + 31.0 * 0.25);
        for i in 0..dst_len {
            let v = down[i * c + ch];
            assert!(v >= lo - 1e-5 && v <= hi + 1e-5);
        }
    }

    let bf16s = f32_to_bf16_vec(&[0.0_f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, 1e-42, -3.5]);
    assert_eq!((bf16s[0].to_bits(), bf16s[1].to_bits()), (0x0000, 0x8000));
    assert!(bf16s[2].is_infinite() && bf16s[2].is_sign_positive());
    assert!(bf16s[3].is_infinite() && bf16s[3].is_sign_negative());
}

#[test]
fn e2e_trace_options_serde_and_make_rng_seed_determinism() -> TestResult {
    let mut opt = TraceOptions::default();
    opt.max_new_tokens = 2048;
    opt.temperature = 0.6;
    opt.top_p = 0.92;
    opt.seed = Some(12345);
    opt.stop_on_svg_close = false;
    assert_trace_options_roundtrip(&opt)?;

    let draw = |s| -> Vec<u64> {
        let mut r = make_rng(Some(s));
        (0..16).map(|_| r.random()).collect()
    };
    assert_eq!(draw(42), draw(42));
    assert_ne!(draw(42), draw(43));
    assert_eq!(
        EngineConfig::default()
            .with_precision(Precision::Q8)
            .precision,
        Precision::Q8
    );
    Ok(())
}

#[test]
fn e2e_corrupt_tokenizer_and_truncated_safetensors_dir_rejection() -> TestResult {
    let dir = tempdir()?;
    write_stub_model_dir(
        dir.path(),
        r#"{"model_type":"deepseek_v2"}"#,
        "{not-valid-json",
        &[1, 2, 3, 4],
    )?;
    assert_eq!(ModelFiles::from_dir(dir.path())?.root_dir, dir.path());
    assert!(matches!(
        SvgEngine::from_dir(dir.path(), Precision::Bf16, 512),
        Err(EngineError::Tokenizer(_) | EngineError::Metal(_))
    ));
    Ok(())
}

// ============================================================================
// 2. macOS Metal GPU High-ID Sampling, KV Reset & MoE Lifecycle Tests (8 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::RwLock;

    use half::bf16;
    use rand::Rng as _;
    use tensa_unlimited_svg::{
        engine::{
            Precision,
            llm::{
                DecodeScratch, IMAGE_TOKEN_ID, KvCache, LLM_DIM, LLM_HEAD_DIM, LLM_HEADS,
                LLM_LAYERS, LLM_NUM_EXPERTS, LLM_ROPE_THETA, LLM_TOP_K, LLM_VOCAB_SIZE, make_rng,
            },
        },
        metal_runtime::{DeviceBuffer, StorageMode, WeightMatrix, ops},
    };

    use super::common::{
        TestRes, TestResult,
        cpu_ref::bf16_to_bits,
        metal::{
            AttnCfg, MoeCfg, MoeWeights, SplitKvScratch, alloc_p, alloc_s, ctx, read_bf16_raw,
            run_batch, run_topp_plain,
        },
        to_bf16, wave_bf16,
    };

    static GATE: RwLock<()> = RwLock::new(());

    #[test]
    fn e2e_metal_topp_sample_bf16_high_id_determinism_pr201_regression_lock() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx();
        let (p1, p2) = (IMAGE_TOKEN_ID as usize, LLM_VOCAB_SIZE - 10);
        let mut logits = vec![bf16::from_f32(0.0); LLM_VOCAB_SIZE];
        logits[p1] = bf16::from_f32(14.0);
        logits[p2] = bf16::from_f32(14.0);

        let lo_ref = run_topp_plain(c, &logits, 1.0, 0.9, 0.15)?;
        let hi_ref = run_topp_plain(c, &logits, 1.0, 0.9, 0.85)?;
        assert_eq!((lo_ref, hi_ref), (p1 as u32, p2 as u32));
        for cycle in 0..10usize {
            assert_eq!(
                run_topp_plain(c, &logits, 1.0, 0.9, 0.15)?,
                lo_ref,
                "lo drift {cycle}"
            );
            assert_eq!(
                run_topp_plain(c, &logits, 1.0, 0.9, 0.85)?,
                hi_ref,
                "hi drift {cycle}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_topp_sample_bf16_seeded_rng_determinism_vs_temp_collapse() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx();
        let mut logits = vec![bf16::from_f32(-5.0); 16_384];
        let peaks = [4_001usize, 8_199, 12_345, 16_300];
        for (id, val) in peaks.into_iter().zip([8.0_f32, 8.2, 8.4, 9.5]) {
            logits[id] = bf16::from_f32(val);
        }

        let sample_seq = |seed: u64| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
            let mut rng = make_rng(Some(seed));
            (0..8)
                .map(|_| run_topp_plain(c, &logits, 1.0, 0.95, rng.random()))
                .collect()
        };
        let (s1, s2) = (sample_seq(2026)?, sample_seq(2026)?);
        assert_eq!(s1, s2);
        assert!(s1.iter().all(|&tok| peaks.contains(&(tok as usize))));
        for &u in &[0.01_f32, 0.5, 0.99] {
            assert_eq!(run_topp_plain(c, &logits, 0.01, 0.9, u)?, 16_300);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_kv_cache_and_decode_scratch_10_cycle_reset_invariants() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx();
        let max_seq = 64usize;
        let (mut kv, _scratch) = (KvCache::alloc(c, max_seq)?, DecodeScratch::alloc(c)?);
        assert!(kv.is_empty());
        assert_eq!((kv.len(), kv.capacity()), (0, max_seq));
        assert_eq!(kv.byte_len(), LLM_LAYERS * 2 * max_seq * LLM_DIM * 2);
        for _ in 0..10 {
            kv.reset();
            assert!(kv.is_empty());
            assert_eq!(kv.len(), 0);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_rope_kv_write_and_split_kv_decode_10_cycle_zero_ghost_state() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx();
        let cfg = AttnCfg::new(LLM_HEADS, LLM_HEAD_DIM, LLM_ROPE_THETA);
        let (max_seq, d) = (16usize, cfg.dim());
        let kc = alloc_p(c, max_seq * d * 2)?;
        let vc = alloc_p(c, max_seq * d * 2)?;
        let split = SplitKvScratch::alloc(c, cfg, 4, StorageMode::Private)?;
        let out = alloc_s(c, d * 2)?;

        let run_3step = |bias: f32| -> Result<Vec<u16>, Box<dyn std::error::Error>> {
            let mut last = vec![bf16::ZERO; d];
            for step in 0..3usize {
                let mk = |m: usize, f: f32, sign: f32, cos: bool| {
                    let v: Vec<bf16> = (0..d)
                        .map(|i| {
                            let x = (i + step * m) as f32 * f + sign * bias;
                            bf16::from_f32(if cos { x.cos() } else { x.sin() })
                        })
                        .collect();
                    c.buffer_from_slice(&v)
                };
                let qb = mk(17, 0.05, 1.0, false)?;
                let kb = mk(23, 0.04, 1.0, true)?;
                let vb = mk(11, 0.03, -1.0, false)?;
                run_batch(c, |b| {
                    cfg.rope_sep(
                        c,
                        b,
                        [qb.view(), kb.view(), vb.view(), kc.view(), vc.view()],
                        1,
                        step,
                    )?;
                    split.decode(
                        c,
                        b,
                        [qb.view(), kc.view(), vc.view(), out.view()],
                        step + 1,
                    )
                })?;
                out.read_into(&mut last)?;
            }
            Ok(bf16_to_bits(&last))
        };

        let (ref_a, ref_b) = (run_3step(0.1)?, run_3step(2.3)?);
        assert_ne!(ref_a, ref_b);
        for cycle in 0..10usize {
            let (bias, exp) = if cycle % 2 == 0 {
                (0.1, &ref_a)
            } else {
                (2.3, &ref_b)
            };
            assert_eq!(&run_3step(bias)?, exp, "KV ghost state cycle {cycle}");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_synthetic_decoder_block_chain_determinism_bf16_q8_q4() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx();
        let (d, inter, vocab) = (64usize, 64usize, 128usize);

        let xi = c.buffer_from_slice(&wave_bf16(d, 0.13, 0.6, false))?;
        let lw = c.buffer_from_slice(&vec![bf16::from_f32(1.0); d])?;
        let gu_bf16 = wave_bf16(2 * inter * d, 0.07, 0.25, true);
        let dn_bf16 = wave_bf16(d * inter, 0.11, 0.25, false);
        let lm_bf16 = wave_bf16(vocab * d, 0.17, 0.3, true);

        for prec in [Precision::Bf16, Precision::Q8, Precision::Q4] {
            let gu_w = WeightMatrix::from_bf16_buffer(
                c,
                c.buffer_from_slice(&gu_bf16)?,
                2 * inter,
                d,
                prec,
            )?;
            let dn_w =
                WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&dn_bf16)?, d, inter, prec)?;
            let lm_w =
                WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&lm_bf16)?, vocab, d, prec)?;

            let run_once = || -> Result<(u32, Vec<f32>), Box<dyn std::error::Error>> {
                let nm = alloc_p(c, d * 2)?;
                let guo = alloc_p(c, 2 * inter * 2)?;
                let io = alloc_p(c, inter * 2)?;
                let hid = alloc_p(c, d * 2)?;
                let l16 = alloc_p(c, vocab * 2)?;
                let l32 = alloc_s(c, vocab * 4)?;
                let bv = alloc_p(c, 256 * 4)?;
                let bi = alloc_p(c, 256 * 4)?;
                let tok = alloc_s(c, 4)?;
                run_batch(c, |b| {
                    ops::rms_norm_bf16(c, b, xi.view(), lw.view(), nm.view(), 1, d, 1e-6)?;
                    ops::linear_weight(c, b, nm.view(), &gu_w, guo.view(), 1)?;
                    ops::swiglu_split_bf16(c, b, guo.view(), io.view(), 1, inter)?;
                    ops::linear_weight(c, b, io.view(), &dn_w, hid.view(), 1)?;
                    ops::residual_add_bf16(c, b, hid.view(), xi.view(), d)?;
                    ops::rms_norm_bf16(c, b, hid.view(), lw.view(), nm.view(), 1, d, 1e-6)?;
                    ops::linear_weight(c, b, nm.view(), &lm_w, l16.view(), 1)?;
                    ops::logits_bf16_to_f32(c, b, l16.view(), l32.view(), vocab)?;
                    ops::argmax_bf16(c, b, l16.view(), bv.view(), bi.view(), tok.view(), vocab)?;
                    Ok(())
                })?;
                Ok((tok.read_scalar::<u32>(0)?, l32.to_vec::<f32>()?))
            };

            let (tok0, log0) = run_once()?;
            assert!((tok0 as usize) < vocab && log0.iter().all(|v| v.is_finite()));
            for cycle in 1..6usize {
                assert_eq!(
                    run_once()?,
                    (tok0, log0.clone()),
                    "prec={prec:?} drift {cycle}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_moe_router_topk6_and_combine_10_cycle_determinism() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx();
        let cfg = MoeCfg {
            s: 1,
            d: 64,
            inter: 64,
            e: LLM_NUM_EXPERTS,
            top_k: LLM_TOP_K,
        };

        let x_bf16 = wave_bf16(cfg.d, 0.19, 0.8, false);
        let xb = c.buffer_from_slice(&x_bf16)?;
        let rwb = c.buffer_from_slice(&wave_bf16(cfg.e * cfg.d, 0.05, 0.3, true))?;
        let sb = c.buffer_from_slice(&to_bf16(
            &(0..cfg.d).map(|i| i as f32 * 0.01).collect::<Vec<_>>(),
        ))?;
        let w = MoeWeights::from_bf16(
            c,
            cfg,
            &wave_bf16(cfg.e * cfg.inter * cfg.d, 0.013, 0.15, false),
            &wave_bf16(cfg.e * cfg.inter * cfg.d, 0.017, 0.15, true),
            &wave_bf16(cfg.e * cfg.d * cfg.inter, 0.023, 0.15, false),
            Precision::Bf16,
        )?;

        type MoeRunOut = (Vec<u32>, Vec<f32>, Vec<u16>);
        let run_moe = || -> TestRes<MoeRunOut> {
            let idx = alloc_s(c, cfg.top_k * 4)?;
            let tw = alloc_s(c, cfg.top_k * 4)?;
            let ib = alloc_p(c, cfg.top_k * cfg.inter * 2)?;
            let hid = c.buffer_from_slice(&x_bf16)?;
            run_batch(c, |b| {
                cfg.run_decode(
                    c,
                    b,
                    &w,
                    [
                        xb.view(),
                        rwb.view(),
                        idx.view(),
                        tw.view(),
                        ib.view(),
                        sb.view(),
                        hid.view(),
                    ],
                )
            })?;
            Ok((
                idx.to_vec::<u32>()?,
                tw.to_vec::<f32>()?,
                bf16_to_bits(&read_bf16_raw(&hid, cfg.d)?),
            ))
        };

        let (idx0, wts0, h0) = run_moe()?;
        assert_eq!(idx0.len(), cfg.top_k);
        assert!(idx0.iter().all(|&id| (id as usize) < cfg.e));
        assert!(wts0.iter().all(|&w| w.is_finite() && w > 0.0));
        assert!(h0.iter().all(|&b| bf16::from_bits(b).to_f32().is_finite()));
        for cycle in 1..10usize {
            assert_eq!(
                run_moe()?,
                (idx0.clone(), wts0.clone(), h0.clone()),
                "MoE drift {cycle}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_scratch_arena_overflow_error_recovery() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx();
        let mut arena = c.alloc_arena(4096, StorageMode::Private)?;
        assert!(arena.reserve(8192).is_err());

        arena.reset();
        let sa = arena.reserve(256)?;
        let sb = arena.reserve(256)?;
        let xb = c.buffer_from_slice(&to_bf16(
            &(0..64).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
        ))?;
        let wb = c.buffer_from_slice(&[bf16::from_f32(1.0); 64])?;
        let out = alloc_s(c, 128)?;

        run_batch(c, |b| {
            ops::rms_norm_bf16(c, b, xb.view(), wb.view(), arena.view(sa)?, 1, 64, 1e-6)?;
            ops::rms_norm_bf16(
                c,
                b,
                arena.view(sa)?,
                wb.view(),
                arena.view(sb)?,
                1,
                64,
                1e-6,
            )?;
            ops::rms_norm_bf16(c, b, arena.view(sb)?, wb.view(), out.view(), 1, 64, 1e-6)?;
            Ok(())
        })?;
        assert!(
            read_bf16_raw(&out, 64)?
                .iter()
                .all(|v| v.to_f32().is_finite())
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_kv_cache_and_scratch_zero_vram_leak_teardown() -> TestResult {
        let _exclusive = GATE.write().map_err(|e| e.to_string())?;
        let c = ctx();
        let before = c.current_allocated_bytes();
        {
            let kv = KvCache::alloc(c, 128)?;
            let scratch = DecodeScratch::alloc(c)?;
            assert!(kv.byte_len() > 0 && !format!("{scratch:?}").is_empty());
            let mut logits = vec![bf16::from_f32(-1.0); 2048];
            logits[1999] = bf16::from_f32(9.0);
            assert_eq!(run_topp_plain(c, &logits, 1.0, 0.9, 0.5)?, 1999);
        }
        let after = c.current_allocated_bytes();
        assert!(
            after <= before + 2 * 1024 * 1024,
            "Metal leak: before={before}, after={after}"
        );
        Ok(())
    }
}
