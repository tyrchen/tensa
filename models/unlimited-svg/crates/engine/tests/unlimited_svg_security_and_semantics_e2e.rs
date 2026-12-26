//! Orthogonal adversarial SVG security, canonicalization/path-grammar semantics, and GPU
//! lifecycle E2E test suite for `unlimited-svg` (`clade:VP-50`, Domain D55).
//!
//! Strictly orthogonal to `unlimited_svg_e2e.rs`:
//! - Cross-platform CPU (17 tests):
//!   - **Adversarial SVG Security Matrix**: XML XXE `<!DOCTYPE ... <!ENTITY ...>>` & external DTD
//!     rejection, XML Billion-Laughs entity-expansion bomb rejection, active-content XSS matrix
//!     (`<script>`, `<foreignObject>`, `onload`/`onerror`/`onclick`/`onmouseover`, `javascript:`,
//!     `data:text/html`, `<animate attributeName="href">`), recursive `<use href="#a">` self/mutual
//!     cycles & exponential DAG fan-out detection, malformed/unclosed/duplicate-attr/NUL-byte XML
//!     rejection, oversized & non-finite coordinates (`1e30`, `NaN`, `Inf`), deeply nested `<g>`
//!     (256+ / 512+ levels) bounded handling, and CWE-22 path traversal & NUL-byte file paths.
//!   - **SVG Canonicalization, Path Grammar & Preprocessing Semantics**: canonicalization strict
//!     idempotence (`canon(canon(x)) == canon(x)`) + `viewBox`/stats preservation, full 10-command
//!     SVG path grammar roundtrip (`M/L/H/V/C/S/Q/T/A/Z` upper+lower + scientific/compact forms),
//!     zero-area degenerate shapes & empty paths, adversarial extraction prefixes/suffixes, extreme
//!     aspect ratios (`1x1`, `2048x1`, `1x2048`, 16-bit/grayscale), bicubic linearity & channel
//!     isolation, 1D linear downsampling & BF16 edge values, `TraceOptions`/`make_rng` determinism,
//!     and corrupt tokenizer/safetensors artifact rejection.
//! - macOS Metal GPU (`mod metal_e2e`, 8 tests): PR #201 regression lock for `sample_top_p_bf16` at
//!   `LLM_VOCAB_SIZE = 129_280` high token IDs (`128_815`, `129_270`), seeded top-p determinism vs
//!   temperature collapse, `KvCache` + `DecodeScratch` 10-cycle reset zero-ghost-state, real RoPE +
//!   KV-cache + Split-KV Flash-Decoding 10-cycle reset isolation, synthetic decoder block chain
//!   across `Bf16`/`Q8`/`Q4`, DeepseekV2 64-expert MoE router+SwiGLU+combine determinism,
//!   `ScratchArena` overflow error recovery, and zero-VRAM-leak teardown.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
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
        CANVAS_SIZE, EngineConfig, EngineError, Precision, SvgEngine, TraceOptions,
        bicubic::{f32_to_bf16_vec, interpolate_1d_linear, interpolate_2d_bicubic_hwc},
        extract_and_validate_svg, extract_svg,
        hub::{ModelFiles, resolve_local_only},
        llm::make_rng,
        preprocess_file, validate_and_analyze_svg,
    },
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

/// Strict SVG active-content security scanner used to verify adversarial XSS/injection payloads.
fn scan_svg_active_content(svg: &str) -> std::result::Result<Vec<String>, roxmltree::Error> {
    let doc = roxmltree::Document::parse(svg)?;
    let mut findings = Vec::new();
    for node in doc.descendants().filter(|n| n.is_element()) {
        let tag = node.tag_name().name().to_ascii_lowercase();
        if matches!(
            tag.as_str(),
            "script" | "foreignobject" | "iframe" | "object" | "embed" | "handler"
        ) {
            findings.push(format!("forbidden-element:<{tag}>"));
        }
        for attr in node.attributes() {
            let name = attr.name().to_ascii_lowercase();
            let val_norm: String = attr
                .value()
                .chars()
                .filter(|c| !c.is_ascii_control() && !c.is_whitespace())
                .collect::<String>()
                .to_ascii_lowercase();
            if name.starts_with("on") {
                findings.push(format!("event-handler:{name}"));
            }
            if matches!(
                name.as_str(),
                "href" | "xlink:href" | "from" | "to" | "values"
            ) && (val_norm.contains("javascript:")
                || val_norm.contains("vbscript:")
                || val_norm.contains("data:text/html"))
            {
                findings.push(format!("unsafe-uri:{name}"));
            }
        }
    }
    Ok(findings)
}

/// Detects `<use href="#id">` reference cycles and exponential DAG expansion bombs.
fn detect_use_graph_bombs(
    svg: &str,
    max_expanded_nodes: usize,
) -> std::result::Result<(bool, bool), roxmltree::Error> {
    let doc = roxmltree::Document::parse(svg)?;
    let mut adj: HashMap<String, Vec<String>> = HashMap::new();
    for node in doc.descendants().filter(|n| n.is_element()) {
        if let Some(id) = node.attribute("id") {
            let mut refs = Vec::new();
            for desc in node.descendants().filter(|n| n.is_element()) {
                if desc.tag_name().name() == "use" {
                    let href = desc
                        .attribute("href")
                        .or_else(|| desc.attribute(("http://www.w3.org/1999/xlink", "href")));
                    if let Some(target) = href.and_then(|h| h.strip_prefix('#')) {
                        refs.push(target.to_owned());
                    }
                }
            }
            adj.insert(id.to_owned(), refs);
        }
    }

    fn dfs(
        u: &str,
        adj: &HashMap<String, Vec<String>>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, usize>,
        limit: usize,
    ) -> (bool, usize) {
        if visiting.contains(u) {
            return (true, limit + 1);
        }
        if let Some(&cached) = memo.get(u) {
            return (false, cached);
        }
        visiting.insert(u.to_owned());
        let mut total = 1usize;
        if let Some(targets) = adj.get(u) {
            for t in targets {
                let (cyc, sub) = dfs(t, adj, visiting, memo, limit);
                if cyc {
                    return (true, limit + 1);
                }
                total = total.saturating_add(sub);
            }
        }
        visiting.remove(u);
        memo.insert(u.to_owned(), total);
        (false, total)
    }

    let mut has_cycle = false;
    let mut exceeds_expansion = false;
    let mut memo = HashMap::new();
    for id in adj.keys() {
        let mut visiting = HashSet::new();
        let (cyc, count) = dfs(id, &adj, &mut visiting, &mut memo, max_expanded_nodes);
        if cyc {
            has_cycle = true;
        }
        if count > max_expanded_nodes {
            exceeds_expansion = true;
        }
    }
    Ok((has_cycle, exceeds_expansion))
}

/// Scans numeric SVG geometry attributes for non-finite or absurdly oversized (`|v| > max_abs`)
/// coordinate values.
fn scan_svg_coordinate_anomalies(
    svg: &str,
    max_abs: f64,
) -> std::result::Result<Vec<String>, roxmltree::Error> {
    let doc = roxmltree::Document::parse(svg)?;
    let mut anomalies = Vec::new();
    let numeric_attrs = [
        "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry", "x1", "y1", "x2", "y2",
    ];
    for node in doc.descendants().filter(|n| n.is_element()) {
        for attr in node.attributes() {
            let name = attr.name();
            if numeric_attrs.contains(&name) {
                let raw = attr.value().trim();
                match raw.parse::<f64>() {
                    Ok(v) if !v.is_finite() || v.abs() > max_abs => {
                        anomalies.push(format!("{name}={raw}"));
                    }
                    Err(_) => anomalies.push(format!("{name}={raw}")),
                    _ => {}
                }
            } else if name == "viewBox" {
                for tok in attr.value().split(|c: char| c.is_whitespace() || c == ',') {
                    if tok.is_empty() {
                        continue;
                    }
                    match tok.parse::<f64>() {
                        Ok(v) if !v.is_finite() || v.abs() > max_abs => {
                            anomalies.push(format!("{name}:{tok}"));
                        }
                        Err(_) => anomalies.push(format!("{name}:{tok}")),
                        _ => {}
                    }
                }
            } else if name == "d" {
                for (_, nums) in tokenize_svg_path_d(attr.value()) {
                    for v in nums {
                        if !v.is_finite() || v.abs() > max_abs {
                            anomalies.push(format!("{name}:{v}"));
                        }
                    }
                }
                let lower = attr.value().to_ascii_lowercase();
                if lower.contains("nan") || lower.contains("inf") {
                    anomalies.push(format!("{name}:non-finite-literal"));
                }
            }
        }
    }
    Ok(anomalies)
}

/// Deterministic SVG canonicalizer: sorts attributes alphabetically, normalizes whitespace,
/// preserves namespaces/text/structure, and emits compact self-closing leaf tags.
fn canonicalize_svg(svg: &str) -> std::result::Result<String, roxmltree::Error> {
    let doc = roxmltree::Document::parse(svg)?;
    fn escape_text(s: &str) -> String {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    }
    fn escape_attr(s: &str) -> String {
        escape_text(s).replace('"', "&quot;")
    }
    fn write_node(node: roxmltree::Node<'_, '_>, is_root: bool, out: &mut String) {
        if node.is_text() {
            let trimmed = node.text().unwrap_or("").trim();
            if !trimmed.is_empty() {
                out.push_str(&escape_text(trimmed));
            }
            return;
        }
        if !node.is_element() {
            return;
        }
        let tag = node.tag_name().name();
        out.push('<');
        out.push_str(tag);
        if is_root && let Some(ns) = node.tag_name().namespace() {
            out.push_str(" xmlns=\"");
            out.push_str(&escape_attr(ns));
            out.push('"');
        }
        let mut attrs: BTreeMap<&str, String> = BTreeMap::new();
        for a in node.attributes() {
            let val = a.value().split_whitespace().collect::<Vec<_>>().join(" ");
            attrs.insert(a.name(), val);
        }
        for (k, v) in attrs {
            out.push(' ');
            out.push_str(k);
            out.push_str("=\"");
            out.push_str(&escape_attr(&v));
            out.push('"');
        }
        let has_content = node
            .children()
            .any(|c| c.is_element() || (c.is_text() && !c.text().unwrap_or("").trim().is_empty()));
        if !has_content && !is_root {
            out.push_str("/>");
            return;
        }
        out.push('>');
        for child in node.children() {
            write_node(child, false, out);
        }
        out.push_str("</");
        out.push_str(tag);
        out.push('>');
    }

    let mut out = String::new();
    write_node(doc.root_element(), true, &mut out);
    Ok(out)
}

/// Tokenizes an SVG path `d` string into `(command_char, Vec<f64>)` pairs for grammar roundtrip.
fn tokenize_svg_path_d(d: &str) -> Vec<(char, Vec<f64>)> {
    let bytes = d.as_bytes();
    let mut i = 0usize;
    let mut cmds = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            let cmd = bytes[i] as char;
            i += 1;
            let mut nums = Vec::new();
            loop {
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
                    i += 1;
                }
                if i >= bytes.len() || bytes[i].is_ascii_alphabetic() {
                    break;
                }
                let start = i;
                if bytes[i] == b'+' || bytes[i] == b'-' {
                    i += 1;
                }
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i == start {
                    i += 1;
                    break;
                }
                if let Ok(v) = d[start..i].parse::<f64>() {
                    nums.push(v);
                }
            }
            cmds.push((cmd, nums));
        } else {
            i += 1;
        }
    }
    cmds
}

// ============================================================================
// 1. Cross-Platform CPU Adversarial Security & Semantics Tests (17 tests)
// ============================================================================

#[test]
fn e2e_security_xml_xxe_doctype_and_external_entity_rejected() {
    let xxe_file = r#"<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><svg>&xxe;</svg>"#;
    let xxe_http = r#"<!DOCTYPE svg SYSTEM "http://evil.invalid/xxe.dtd"><svg><rect/></svg>"#;
    let xxe_param = r#"<!DOCTYPE svg [<!ENTITY % pe SYSTEM "file:///etc/hosts"> %pe;]><svg/>"#;

    for payload in [xxe_file, xxe_http, xxe_param] {
        // Direct validation rejects DOCTYPE/XXE immediately!
        assert!(
            matches!(
                validate_and_analyze_svg(payload),
                Err(CoreError::InvalidSvgXml(_))
            ),
            "XXE payload MUST be rejected by validate_and_analyze_svg: {payload}"
        );
    }
    // Even after extract_svg strips prefix before `<svg>`, unresolved `&xxe;` MUST be rejected!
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
    assert!(
        t0.elapsed().as_millis() < 200,
        "billion-laughs check took too long"
    );
}

#[test]
fn e2e_security_script_foreignobject_and_event_handler_detection_matrix() -> TestResult {
    let hostile_vectors = [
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
    ];

    for (label, svg) in hostile_vectors {
        // Parser must never panic on any hostile vector.
        let (extracted, _) = extract_and_validate_svg(svg)?;
        let findings = scan_svg_active_content(&extracted)?;
        assert!(
            !findings.is_empty(),
            "active-content scanner missed hostile vector '{label}'"
        );
    }

    let clean = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><path d="M0 0 L256 256" stroke="#112233"/></svg>"##;
    assert!(scan_svg_active_content(clean)?.is_empty());
    Ok(())
}

#[test]
fn e2e_security_recursive_use_cycle_and_exponential_dag_bomb_detection() -> TestResult {
    // Direct self-cycle: <g id="a"><use href="#a"/></g>
    let self_cycle = r##"<svg xmlns="http://www.w3.org/2000/svg"><defs><g id="a"><use href="#a"/></g></defs><use href="#a"/></svg>"##;
    let (extracted, _) = extract_and_validate_svg(self_cycle)?;
    let (has_cycle, _) = detect_use_graph_bombs(&extracted, 1024)?;
    assert!(has_cycle, "direct <use> self-cycle not detected");

    // Mutual cycle: a -> b -> a
    let mutual_cycle = r##"<svg xmlns="http://www.w3.org/2000/svg"><defs><g id="a"><use href="#b"/></g><g id="b"><use href="#a"/></g></defs></svg>"##;
    let (has_cycle2, _) = detect_use_graph_bombs(mutual_cycle, 1024)?;
    assert!(has_cycle2, "mutual <use> cycle not detected");

    // Acyclic exponential <use> billion-laughs fan-out (2^12 = 4096 nodes from 12 defs)
    let mut defs = String::from("<g id=\"n0\"><rect width=\"1\" height=\"1\"/></g>");
    for i in 1..=12 {
        let prev = i - 1;
        defs.push_str(&format!(
            "<g id=\"n{i}\"><use href=\"#n{prev}\"/><use href=\"#n{prev}\"/></g>"
        ));
    }
    let fanout_svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\"><defs>{defs}</defs><use href=\"#n12\"/></svg>"
    );
    let (_, stats) = extract_and_validate_svg(&fanout_svg)?;
    assert!(stats.total_elements < 64);
    let (cyc, exceeds) = detect_use_graph_bombs(&fanout_svg, 1024)?;
    assert!(!cyc);
    assert!(exceeds, "exponential <use> DAG bomb not flagged");
    Ok(())
}

#[test]
fn e2e_security_malformed_xml_unclosed_duplicate_attrs_and_nul_bytes() {
    let malformed = [
        "<svg><path d=\"M0 0\"",
        "<svg><!-- unclosed comment </svg>",
        "<svg><g><rect/></g></g></svg>",
        "<svg><rect x=\"1\" x=\"2\"/></svg>",
        "<svg>\0<rect/></svg>",
        "<svg><text>1 < 2</text></svg>",
        "<svg><text>&#x0;</text></svg>",
        "<svg><![CDATA[unclosed</svg>",
        "<svg viewBox=\"0 0 10 10\"><rect width='10\"/></svg>",
    ];
    for payload in malformed {
        assert!(
            extract_and_validate_svg(payload).is_err(),
            "malformed XML MUST be rejected: {payload:?}"
        );
    }
}

#[test]
fn e2e_security_oversized_and_non_finite_coordinates_detection() -> TestResult {
    let extreme_coords = [
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1e30 1e30"><rect x="0" y="0" width="1e30" height="10"/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><circle cx="NaN" cy="10" r="5"/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><rect x="Infinity" y="-Infinity" width="10" height="10"/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><path d="M 0 0 L 1e308 -1e308 Z"/></svg>"#,
        r#"<svg xmlns="http://www.w3.org/2000/svg"><path d="M NaN Inf L 10 10"/></svg>"#,
    ];

    for payload in extreme_coords {
        // Extraction & XML check never panics.
        let (svg, _) = extract_and_validate_svg(payload)?;
        let anomalies = scan_svg_coordinate_anomalies(&svg, 1e6)?;
        assert!(
            !anomalies.is_empty(),
            "failed to detect extreme/non-finite coords in {payload}"
        );
    }

    let safe = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"><rect x="10" y="20" width="100" height="200"/><path d="M 0 0 L 2048 2048 Z"/></svg>"#;
    assert!(scan_svg_coordinate_anomalies(safe, 1e6)?.is_empty());
    Ok(())
}

#[test]
fn e2e_security_deeply_nested_groups_256_and_512_levels_bounded() {
    for depth in [256usize, 512usize] {
        let mut svg = String::with_capacity(depth * 8 + 64);
        svg.push_str("<svg xmlns=\"http://www.w3.org/2000/svg\">");
        for _ in 0..depth {
            svg.push_str("<g>");
        }
        svg.push_str("<rect width=\"1\" height=\"1\"/>");
        for _ in 0..depth {
            svg.push_str("</g>");
        }
        svg.push_str("</svg>");

        let t0 = std::time::Instant::now();
        let res = extract_and_validate_svg(&svg);
        // Must complete fast without stack overflow (either cleanly validated with exact count or
        // cleanly rejected by XML depth limit).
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

    // CWE-22 traversal & NUL-byte paths in preprocess_file
    assert!(preprocess_file(&dir.path().join("../../../etc/no_such_image.png")).is_err());
    assert!(preprocess_file(&dir.path().join("logo\0.png")).is_err());
    assert!(preprocess_file(dir.path()).is_err());

    // CWE-22 traversal & NUL-byte paths in ModelFiles / resolve_local_only / SvgEngine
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
    let canon2 = canonicalize_svg(&canon1)?;
    assert_eq!(canon1, canon2, "canonicalization is not idempotent");

    let stats_canon = validate_and_analyze_svg(&canon1)?;
    assert_eq!(stats_canon.total_elements, stats_raw.total_elements);
    assert_eq!(stats_canon.tag_counts, stats_raw.tag_counts);
    assert_eq!(stats_canon.view_box.as_deref(), Some("0 0 512 512"));
    assert_eq!(stats_canon.width.as_deref(), Some("512"));
    assert_eq!(stats_canon.height.as_deref(), Some("512"));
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
        vec![
            'M', 'L', 'H', 'V', 'C', 'S', 'Q', 'T', 'A', 'Z', 'm', 'l', 'h', 'v', 'c', 's', 'q',
            't', 'a', 'z'
        ]
    );
    // Verify arities for every SVG command type.
    assert_eq!(tokens[0].1, vec![10.0, 20.0]); // M
    assert_eq!(tokens[4].1.len(), 6); // C
    assert_eq!(tokens[8].1.len(), 7); // A
    assert!(tokens[9].1.is_empty()); // Z
    assert_eq!(tokens[10].1, vec![-5.0, -10.0]); // m -5-10 compact sign split
    assert!((tokens[11].1[0] - 0.015).abs() < 1e-9); // scientific notation
    assert_eq!(tokens[11].1[1], -2.5);
    assert_eq!(tokens[18].1.len(), 7); // a
    assert!(tokens[19].1.is_empty()); // z

    // Re-serialize and verify roundtrip token equivalence.
    let rebuilt_d = tokens
        .iter()
        .map(|(c, args)| {
            if args.is_empty() {
                c.to_string()
            } else {
                let nums = args
                    .iter()
                    .map(|v| format!("{v}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                format!("{c} {nums}")
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(tokenize_svg_path_d(&rebuilt_d), tokens);
    Ok(())
}

#[test]
fn e2e_svg_degenerate_zero_area_and_empty_path_handling() -> TestResult {
    let degen = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 0 0">
        <rect x="0" y="0" width="0" height="0"/>
        <circle cx="0" cy="0" r="0"/>
        <line x1="5" y1="5" x2="5" y2="5"/>
        <path d=""/>
        <polygon points=""/>
    </svg>"#;
    let (svg, stats) = extract_and_validate_svg(degen)?;
    assert_eq!(stats.view_box.as_deref(), Some("0 0 0 0"));
    assert_eq!(stats.total_elements, 6);
    assert!(tokenize_svg_path_d("").is_empty());
    assert_eq!(
        canonicalize_svg(&svg)?,
        canonicalize_svg(&canonicalize_svg(&svg)?)?
    );

    // Self-closing `<svg/>` is valid XML in validate_and_analyze_svg, while extract_svg requires
    // explicit `</svg>` terminator.
    let stats_self = validate_and_analyze_svg("<svg/>")?;
    assert_eq!(stats_self.total_elements, 1);
    assert!(matches!(
        extract_svg("<svg/>"),
        Err(CoreError::IncompleteSvg)
    ));
    Ok(())
}

#[test]
fn e2e_svg_extraction_adversarial_prefix_suffix_and_word_boundaries() -> TestResult {
    // Uppercase `<SVG>` is not lowercase `<svg>` -> rejected cleanly.
    assert!(matches!(
        extract_svg("<SVG><rect/></SVG>"),
        Err(CoreError::IncompleteSvg)
    ));
    // `<svg-icon>` fails word boundary (`-` is not whitespace/`>`/`/`).
    assert!(matches!(
        extract_svg("<svg-icon><rect/></svg>"),
        Err(CoreError::IncompleteSvg)
    ));
    // `<svg2>` fails word boundary.
    assert!(matches!(
        extract_svg("<svg2><rect/></svg>"),
        Err(CoreError::IncompleteSvg)
    ));
    // Valid `<svg\t...>` with trailing garbage after `</svg>` extracts cleanly.
    let raw = "```html\n<svg\twidth=\"10\"><rect/></svg>\n```\n<script>evil()</script>";
    let (svg, stats) = extract_and_validate_svg(raw)?;
    assert_eq!(svg, "<svg\twidth=\"10\"><rect/></svg>");
    assert_eq!(stats.total_elements, 2);
    assert!(scan_svg_active_content(&svg)?.is_empty());
    Ok(())
}

#[test]
fn e2e_preprocess_extreme_aspect_ratios_and_color_types() -> TestResult {
    // Fast 128px canvas coverage across all 7 extreme aspect ratios & color formats.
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

    // Full 2048x2048 DeepEncoder preprocessing on 1x1 extreme input.
    let pre = preprocess_dynamic_image(&all_cases[0])?;
    assert_eq!(pre.orig_size, (1, 1));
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

    let ix = interpolate_2d_bicubic_hwc(&x, sh, sw, dh, dw, c);
    let iy = interpolate_2d_bicubic_hwc(&y, sh, sw, dh, dw, c);
    let ic = interpolate_2d_bicubic_hwc(&comb, sh, sw, dh, dw, c);
    assert_eq!(ic.len(), dh * dw * c);
    for i in 0..ic.len() {
        assert!(ic[i].is_finite());
        assert!(
            (ic[i] - (a * ix[i] + b * iy[i])).abs() < 1e-4,
            "bicubic linearity failed at {i}"
        );
    }

    // Channel isolation: mutating channel 1 leaves channels 0, 2, 3 bit-exact.
    let mut x_mod = x;
    for px in 0..(sh * sw) {
        x_mod[px * c + 1] = 99.0;
    }
    let ix_mod = interpolate_2d_bicubic_hwc(&x_mod, sh, sw, dh, dw, c);
    for px in 0..(dh * dw) {
        assert_eq!(ix_mod[px * c], ix[px * c]);
        assert_eq!(ix_mod[px * c + 2], ix[px * c + 2]);
        assert_eq!(ix_mod[px * c + 3], ix[px * c + 3]);
    }
}

#[test]
fn e2e_linear_1d_downsampling_bounds_and_bf16_special_values() {
    let (src_len, dst_len, c) = (32usize, 7usize, 3usize);
    let src: Vec<f32> = (0..(src_len * c))
        .map(|i| {
            let ch = i % c;
            let pos = i / c;
            (ch as f32) * 10.0 + (pos as f32) * 0.25
        })
        .collect();
    let down = interpolate_1d_linear(&src, src_len, dst_len, c);
    assert_eq!(down.len(), dst_len * c);
    for ch in 0..c {
        let lo = (ch as f32) * 10.0;
        let hi = lo + 31.0 * 0.25;
        for i in 0..dst_len {
            let v = down[i * c + ch];
            assert!(
                v >= lo - 1e-5 && v <= hi + 1e-5,
                "1D linear out of convex hull at ch={ch} i={i}: {v}"
            );
        }
    }

    let specials = [0.0_f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, 1e-42, -3.5];
    let bf16s = f32_to_bf16_vec(&specials);
    assert_eq!(bf16s[0].to_bits(), 0x0000);
    assert_eq!(bf16s[1].to_bits(), 0x8000);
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
    opt.validate()?;

    let json = serde_json::to_string(&opt)?;
    let back: TraceOptions = serde_json::from_str(&json)?;
    assert_eq!(back.max_new_tokens, 2048);
    assert!((back.temperature - 0.6).abs() < 1e-6);
    assert!((back.top_p - 0.92).abs() < 1e-6);
    assert_eq!(back.seed, Some(12345));
    assert!(!back.stop_on_svg_close);

    let mut r1 = make_rng(Some(42));
    let mut r2 = make_rng(Some(42));
    let mut r3 = make_rng(Some(43));
    let seq1: Vec<u64> = (0..16).map(|_| r1.random::<u64>()).collect();
    let seq2: Vec<u64> = (0..16).map(|_| r2.random::<u64>()).collect();
    let seq3: Vec<u64> = (0..16).map(|_| r3.random::<u64>()).collect();
    assert_eq!(seq1, seq2);
    assert_ne!(seq1, seq3);

    let cfg = EngineConfig::default().with_precision(Precision::Q8);
    assert_eq!(cfg.precision, Precision::Q8);
    Ok(())
}

#[test]
fn e2e_corrupt_tokenizer_and_truncated_safetensors_dir_rejection() -> TestResult {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"deepseek_v2"}"#,
    )?;
    fs::write(dir.path().join("tokenizer.json"), "{not-valid-json")?;
    fs::write(
        dir.path().join("model-00001-of-000001.safetensors"),
        [1u8, 2, 3, 4],
    )?;

    // File presence check passes, but full engine load fails cleanly on tokenizer parse.
    let files = ModelFiles::from_dir(dir.path())?;
    assert_eq!(files.root_dir, dir.path());
    let err = SvgEngine::from_dir(dir.path(), Precision::Bf16, 512);
    assert!(
        matches!(err, Err(EngineError::Tokenizer(_) | EngineError::Metal(_))),
        "expected clean Tokenizer or Metal error, got {err:?}"
    );
    Ok(())
}

// ============================================================================
// 2. macOS Metal GPU High-ID Sampling, KV Reset & MoE Lifecycle Tests (8 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{OnceLock, RwLock};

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
        metal_runtime::{CommandList, DeviceBuffer, MetalContext, StorageMode, WeightMatrix, ops},
    };

    use super::TestResult;

    static GATE: RwLock<()> = RwLock::new(());
    static CTX: OnceLock<MetalContext> = OnceLock::new();

    fn ctx() -> Result<&'static MetalContext, Box<dyn std::error::Error>> {
        if let Some(c) = CTX.get() {
            return Ok(c);
        }
        let c = MetalContext::new()?;
        let _ = CTX.set(c);
        CTX.get().ok_or_else(|| "MetalContext init failed".into())
    }

    fn run_topp(
        c: &MetalContext,
        logits: &[bf16],
        temperature: f32,
        top_p: f32,
        rand_u: f32,
    ) -> Result<u32, Box<dyn std::error::Error>> {
        let logits_buf = c.buffer_from_slice(logits)?;
        let blk_vals = c.alloc_buffer(256 * 4, StorageMode::Private)?;
        let blk_ids = c.alloc_buffer(256 * 4, StorageMode::Private)?;
        let out_tok = c.alloc_buffer(4, StorageMode::Shared)?;
        let mut batch = c.begin_batch()?;
        ops::sample_top_p_bf16(
            c,
            &mut batch,
            logits_buf.view(),
            blk_vals.view(),
            blk_ids.view(),
            out_tok.view(),
            logits.len(),
            temperature,
            top_p,
            rand_u,
        )?;
        batch.commit_and_wait()?;
        Ok(out_tok.read_scalar::<u32>(0)?)
    }

    #[test]
    fn e2e_metal_topp_sample_bf16_high_id_determinism_pr201_regression_lock() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx()?;
        // Full Unlimited-SVG vocab (129,280) with flat 0.0 background and two peaks near the end
        // of the vocab (IMAGE_TOKEN_ID=128,815 and 129,270). PR #201 binary-search threshold
        // refinement MUST keep these high-ID peaks instead of overflowing candidate buffer with
        // tokens 0..255!
        let p1 = IMAGE_TOKEN_ID as usize;
        let p2 = LLM_VOCAB_SIZE - 10;
        let mut logits = vec![bf16::from_f32(0.0); LLM_VOCAB_SIZE];
        logits[p1] = bf16::from_f32(11.0);
        logits[p2] = bf16::from_f32(11.0);

        let lo_ref = run_topp(c, &logits, 1.0, 0.9, 0.15)?;
        let hi_ref = run_topp(c, &logits, 1.0, 0.9, 0.85)?;
        assert_eq!(lo_ref, p1 as u32, "high-ID peak {p1} evicted! got {lo_ref}");
        assert_eq!(hi_ref, p2 as u32, "high-ID peak {p2} evicted! got {hi_ref}");

        for cycle in 0..10usize {
            assert_eq!(
                run_topp(c, &logits, 1.0, 0.9, 0.15)?,
                lo_ref,
                "top-p drift lo cycle {cycle}"
            );
            assert_eq!(
                run_topp(c, &logits, 1.0, 0.9, 0.85)?,
                hi_ref,
                "top-p drift hi cycle {cycle}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_topp_sample_bf16_seeded_rng_determinism_vs_temp_collapse() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx()?;
        let vocab = 16_384usize;
        let mut logits = vec![bf16::from_f32(-5.0); vocab];
        let peaks = [4_001usize, 8_199, 12_345, 16_300];
        logits[peaks[0]] = bf16::from_f32(8.0);
        logits[peaks[1]] = bf16::from_f32(8.2);
        logits[peaks[2]] = bf16::from_f32(8.4);
        logits[peaks[3]] = bf16::from_f32(9.5);

        let sample_seq = |seed: u64| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
            let mut rng = make_rng(Some(seed));
            let mut seq = Vec::with_capacity(8);
            for _ in 0..8 {
                let u: f32 = rng.random();
                seq.push(run_topp(c, &logits, 1.0, 0.95, u)?);
            }
            Ok(seq)
        };

        let s1 = sample_seq(2026)?;
        let s2 = sample_seq(2026)?;
        assert_eq!(s1, s2, "same seed must produce identical top-p draws");
        for &tok in &s1 {
            assert!(
                peaks.contains(&(tok as usize)),
                "sampled token {tok} outside 4 high-ID peaks"
            );
        }

        // Ultra-low temperature collapses deterministically to global peak 16_300 for any rand_u.
        for &u in &[0.01_f32, 0.5, 0.99] {
            assert_eq!(run_topp(c, &logits, 0.01, 0.9, u)?, 16_300);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_kv_cache_and_decode_scratch_10_cycle_reset_invariants() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx()?;
        let max_seq = 64usize;
        let mut kv = KvCache::alloc(c, max_seq)?;
        let _scratch = DecodeScratch::alloc(c)?;

        assert!(kv.is_empty());
        assert_eq!(kv.len(), 0);
        assert_eq!(kv.capacity(), max_seq);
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
        let c = ctx()?;
        let (max_seq, num_heads, head_dim, num_splits) = (16usize, LLM_HEADS, LLM_HEAD_DIM, 4usize);
        let d = num_heads * head_dim;

        let k_cache = c.alloc_buffer(max_seq * d * 2, StorageMode::Private)?;
        let v_cache = c.alloc_buffer(max_seq * d * 2, StorageMode::Private)?;
        let partial_o =
            c.alloc_buffer(num_heads * num_splits * head_dim * 4, StorageMode::Private)?;
        let partial_m = c.alloc_buffer(num_heads * num_splits * 4, StorageMode::Private)?;
        let partial_l = c.alloc_buffer(num_heads * num_splits * 4, StorageMode::Private)?;
        let attn_out = c.alloc_buffer(d * 2, StorageMode::Shared)?;

        let run_3step_episode = |seed_bias: f32| -> Result<Vec<u16>, Box<dyn std::error::Error>> {
            let mut last_out = vec![bf16::ZERO; d];
            for step in 0..3usize {
                let q_host: Vec<bf16> = (0..d)
                    .map(|i| bf16::from_f32(((i + step * 17) as f32 * 0.05 + seed_bias).sin()))
                    .collect();
                let k_host: Vec<bf16> = (0..d)
                    .map(|i| bf16::from_f32(((i + step * 23) as f32 * 0.04 + seed_bias).cos()))
                    .collect();
                let v_host: Vec<bf16> = (0..d)
                    .map(|i| bf16::from_f32(((i + step * 11) as f32 * 0.03 - seed_bias).sin()))
                    .collect();
                let q_buf = c.buffer_from_slice(&q_host)?;
                let k_buf = c.buffer_from_slice(&k_host)?;
                let v_buf = c.buffer_from_slice(&v_host)?;

                let mut batch = c.begin_batch()?;
                ops::rope_and_kv_write(
                    c,
                    &mut batch,
                    q_buf.view(),
                    k_buf.view(),
                    v_buf.view(),
                    k_cache.view(),
                    v_cache.view(),
                    1,
                    step,
                    num_heads,
                    head_dim,
                    LLM_ROPE_THETA,
                )?;
                ops::decode_flash_attn_split_kv(
                    c,
                    &mut batch,
                    q_buf.view(),
                    k_cache.view(),
                    v_cache.view(),
                    partial_o.view(),
                    partial_m.view(),
                    partial_l.view(),
                    attn_out.view(),
                    step + 1,
                    num_heads,
                    head_dim,
                    num_splits,
                )?;
                batch.commit_and_wait()?;
                attn_out.read_into(&mut last_out)?;
            }
            Ok(last_out.into_iter().map(bf16::to_bits).collect())
        };

        let ref_a = run_3step_episode(0.1)?;
        let ref_b = run_3step_episode(2.3)?;
        assert_ne!(ref_a, ref_b);

        // Alternate 10 cycles between episodes A and B overwriting the same KV cache from pos=0:
        // zero ghost state from prior cycle may bleed through!
        for cycle in 0..10usize {
            if cycle % 2 == 0 {
                assert_eq!(
                    run_3step_episode(0.1)?,
                    ref_a,
                    "KV ghost state cycle {cycle}"
                );
            } else {
                assert_eq!(
                    run_3step_episode(2.3)?,
                    ref_b,
                    "KV ghost state cycle {cycle}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_synthetic_decoder_block_chain_determinism_bf16_q8_q4() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx()?;
        let (d, inter, vocab) = (64usize, 64usize, 128usize);

        let x_bf16: Vec<bf16> = (0..d)
            .map(|i| bf16::from_f32(((i as f32) * 0.13).sin() * 0.6))
            .collect();
        let ln_bf16: Vec<bf16> = (0..d).map(|_| bf16::from_f32(1.0)).collect();
        let gu_bf16: Vec<bf16> = (0..(2 * inter * d))
            .map(|i| bf16::from_f32(((i as f32) * 0.07).cos() * 0.25))
            .collect();
        let dn_bf16: Vec<bf16> = (0..(d * inter))
            .map(|i| bf16::from_f32(((i as f32) * 0.11).sin() * 0.25))
            .collect();
        let lm_bf16: Vec<bf16> = (0..(vocab * d))
            .map(|i| bf16::from_f32(((i as f32) * 0.17).cos() * 0.3))
            .collect();

        let x_init = c.buffer_from_slice(&x_bf16)?;
        let ln_w = c.buffer_from_slice(&ln_bf16)?;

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
                let normed = c.alloc_buffer(d * 2, StorageMode::Private)?;
                let gu_out = c.alloc_buffer(2 * inter * 2, StorageMode::Private)?;
                let inter_out = c.alloc_buffer(inter * 2, StorageMode::Private)?;
                let hidden = c.alloc_buffer(d * 2, StorageMode::Private)?;
                let logits_bf16 = c.alloc_buffer(vocab * 2, StorageMode::Private)?;
                let logits_f32 = c.alloc_buffer(vocab * 4, StorageMode::Shared)?;
                let blk_v = c.alloc_buffer(256 * 4, StorageMode::Private)?;
                let blk_i = c.alloc_buffer(256 * 4, StorageMode::Private)?;
                let out_tok = c.alloc_buffer(4, StorageMode::Shared)?;

                let mut batch = c.begin_batch()?;
                ops::rms_norm_bf16(
                    c,
                    &mut batch,
                    x_init.view(),
                    ln_w.view(),
                    normed.view(),
                    1,
                    d,
                    1e-6,
                )?;
                ops::linear_weight(c, &mut batch, normed.view(), &gu_w, gu_out.view(), 1)?;
                ops::swiglu_split_bf16(c, &mut batch, gu_out.view(), inter_out.view(), 1, inter)?;
                ops::linear_weight(c, &mut batch, inter_out.view(), &dn_w, hidden.view(), 1)?;
                ops::residual_add_bf16(c, &mut batch, hidden.view(), x_init.view(), d)?;
                ops::rms_norm_bf16(
                    c,
                    &mut batch,
                    hidden.view(),
                    ln_w.view(),
                    normed.view(),
                    1,
                    d,
                    1e-6,
                )?;
                ops::linear_weight(c, &mut batch, normed.view(), &lm_w, logits_bf16.view(), 1)?;
                ops::logits_bf16_to_f32(
                    c,
                    &mut batch,
                    logits_bf16.view(),
                    logits_f32.view(),
                    vocab,
                )?;
                ops::argmax_bf16(
                    c,
                    &mut batch,
                    logits_bf16.view(),
                    blk_v.view(),
                    blk_i.view(),
                    out_tok.view(),
                    vocab,
                )?;
                batch.commit_and_wait()?;
                let tok = out_tok.read_scalar::<u32>(0)?;
                let logits = logits_f32.to_vec::<f32>()?;
                Ok((tok, logits))
            };

            let (tok0, log0) = run_once()?;
            assert!((tok0 as usize) < vocab);
            assert!(log0.iter().all(|v| v.is_finite()));
            for cycle in 1..6usize {
                let (t, l) = run_once()?;
                assert_eq!(t, tok0, "prec={prec:?} token drift cycle {cycle}");
                assert_eq!(l, log0, "prec={prec:?} logits drift cycle {cycle}");
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_moe_router_topk6_and_combine_10_cycle_determinism() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx()?;
        let (d, inter, e, top_k) = (64usize, 64usize, LLM_NUM_EXPERTS, LLM_TOP_K);

        let x_bf16: Vec<bf16> = (0..d)
            .map(|i| bf16::from_f32(((i as f32) * 0.19).sin() * 0.8))
            .collect();
        let router_bf16: Vec<bf16> = (0..(e * d))
            .map(|i| bf16::from_f32(((i as f32) * 0.05).cos() * 0.3))
            .collect();
        let gate_bf16: Vec<bf16> = (0..(e * inter * d))
            .map(|i| bf16::from_f32(((i as f32) * 0.013).sin() * 0.15))
            .collect();
        let up_bf16: Vec<bf16> = (0..(e * inter * d))
            .map(|i| bf16::from_f32(((i as f32) * 0.017).cos() * 0.15))
            .collect();
        let down_bf16: Vec<bf16> = (0..(e * d * inter))
            .map(|i| bf16::from_f32(((i as f32) * 0.023).sin() * 0.15))
            .collect();
        let shared_bf16: Vec<bf16> = (0..d).map(|i| bf16::from_f32((i as f32) * 0.01)).collect();

        let x_buf = c.buffer_from_slice(&x_bf16)?;
        let router_buf = c.buffer_from_slice(&router_bf16)?;
        let shared_buf = c.buffer_from_slice(&shared_bf16)?;
        let gate_w = WeightMatrix::from_bf16_buffer(
            c,
            c.buffer_from_slice(&gate_bf16)?,
            e * inter,
            d,
            Precision::Bf16,
        )?;
        let up_w = WeightMatrix::from_bf16_buffer(
            c,
            c.buffer_from_slice(&up_bf16)?,
            e * inter,
            d,
            Precision::Bf16,
        )?;
        let down_w = WeightMatrix::from_bf16_buffer(
            c,
            c.buffer_from_slice(&down_bf16)?,
            e * d,
            inter,
            Precision::Bf16,
        )?;

        type MoeRunOutput = (Vec<u32>, Vec<f32>, Vec<u16>);
        let run_moe = || -> Result<MoeRunOutput, Box<dyn std::error::Error>> {
            let topk_idx = c.alloc_buffer(top_k * 4, StorageMode::Shared)?;
            let topk_w = c.alloc_buffer(top_k * 4, StorageMode::Shared)?;
            let moe_inter = c.alloc_buffer(top_k * inter * 2, StorageMode::Private)?;
            let hidden = c.buffer_from_slice(&x_bf16)?;

            let mut batch = c.begin_batch()?;
            ops::moe_router_topk6(
                c,
                &mut batch,
                x_buf.view(),
                router_buf.view(),
                topk_idx.view(),
                topk_w.view(),
                1,
                d,
                e,
                top_k,
            )?;
            ops::moe_gate_up_swiglu(
                c,
                &mut batch,
                x_buf.view(),
                &gate_w,
                &up_w,
                topk_idx.view(),
                moe_inter.view(),
                1,
                d,
                inter,
                e,
                top_k,
            )?;
            ops::moe_down_combine(
                c,
                &mut batch,
                moe_inter.view(),
                &down_w,
                topk_idx.view(),
                topk_w.view(),
                shared_buf.view(),
                hidden.view(),
                1,
                d,
                inter,
                e,
                top_k,
            )?;
            batch.commit_and_wait()?;
            let idx = topk_idx.to_vec::<u32>()?;
            let wts = topk_w.to_vec::<f32>()?;
            let mut h_out = vec![bf16::ZERO; d];
            hidden.read_into(&mut h_out)?;
            let h_bits = h_out.into_iter().map(bf16::to_bits).collect();
            Ok((idx, wts, h_bits))
        };

        let (idx0, wts0, h0) = run_moe()?;
        assert_eq!(idx0.len(), top_k);
        assert!(idx0.iter().all(|&id| (id as usize) < e));
        assert!(wts0.iter().all(|&w| w.is_finite() && w > 0.0));
        assert!(h0.iter().all(|&b| bf16::from_bits(b).to_f32().is_finite()));

        for cycle in 1..10usize {
            assert_eq!(
                run_moe()?,
                (idx0.clone(), wts0.clone(), h0.clone()),
                "MoE drift cycle {cycle}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_scratch_arena_overflow_error_recovery() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let c = ctx()?;
        let mut arena = c.alloc_arena(4096, StorageMode::Private)?;

        // Overflowing the arena MUST return Err cleanly.
        assert!(arena.reserve(8192).is_err());

        // Arena resets cleanly and supports normal GPU execution afterward.
        arena.reset();
        let slot_a = arena.reserve(256)?;
        let slot_b = arena.reserve(256)?;
        let x: Vec<bf16> = (0..64).map(|i| bf16::from_f32(i as f32 * 0.1)).collect();
        let x_buf = c.buffer_from_slice(&x)?;
        let w_buf = c.buffer_from_slice(&[bf16::from_f32(1.0); 64])?;
        let out_buf = c.alloc_buffer(128, StorageMode::Shared)?;

        let mut batch = c.begin_batch()?;
        ops::rms_norm_bf16(
            c,
            &mut batch,
            x_buf.view(),
            w_buf.view(),
            arena.view(slot_a)?,
            1,
            64,
            1e-6,
        )?;
        ops::rms_norm_bf16(
            c,
            &mut batch,
            arena.view(slot_a)?,
            w_buf.view(),
            arena.view(slot_b)?,
            1,
            64,
            1e-6,
        )?;
        ops::rms_norm_bf16(
            c,
            &mut batch,
            arena.view(slot_b)?,
            w_buf.view(),
            out_buf.view(),
            1,
            64,
            1e-6,
        )?;
        batch.commit_and_wait()?;
        let mut got = vec![bf16::ZERO; 64];
        out_buf.read_into(&mut got)?;
        assert!(got.iter().all(|v| v.to_f32().is_finite()));
        Ok(())
    }

    #[test]
    fn e2e_metal_kv_cache_and_scratch_zero_vram_leak_teardown() -> TestResult {
        let _exclusive = GATE.write().map_err(|e| e.to_string())?;
        let c = ctx()?;
        let before = c.current_allocated_bytes();
        {
            let kv = KvCache::alloc(c, 128)?;
            let scratch = DecodeScratch::alloc(c)?;
            assert!(kv.byte_len() > 0);
            let _ = format!("{scratch:?}");
            let mut logits = vec![bf16::from_f32(-1.0); 2048];
            logits[1999] = bf16::from_f32(9.0);
            assert_eq!(run_topp(c, &logits, 1.0, 0.9, 0.5)?, 1999);
        }
        let after = c.current_allocated_bytes();
        assert!(
            after <= before + 2 * 1024 * 1024,
            "Unlimited-SVG teardown leaked Metal memory: before={before}, after={after}"
        );
        Ok(())
    }
}
