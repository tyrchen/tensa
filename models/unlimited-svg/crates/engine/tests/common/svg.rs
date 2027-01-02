//! Shared SVG security scanners, canonicalizer, path tokenizer, and fixture builders.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};

/// Strict SVG active-content security scanner used to verify adversarial XSS/injection payloads.
pub fn scan_svg_active_content(svg: &str) -> Result<Vec<String>, roxmltree::Error> {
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
            let val: String = attr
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
            ) && (val.contains("javascript:")
                || val.contains("vbscript:")
                || val.contains("data:text/html"))
            {
                findings.push(format!("unsafe-uri:{name}"));
            }
        }
    }
    Ok(findings)
}

/// Detects `<use href="#id">` reference cycles and exponential DAG expansion bombs.
pub fn detect_use_graph_bombs(
    svg: &str,
    max_expanded_nodes: usize,
) -> Result<(bool, bool), roxmltree::Error> {
    let doc = roxmltree::Document::parse(svg)?;
    let mut adj: HashMap<String, Vec<String>> = HashMap::new();
    for node in doc.descendants().filter(|n| n.is_element()) {
        if let Some(id) = node.attribute("id") {
            let refs = node
                .descendants()
                .filter(|n| n.is_element() && n.tag_name().name() == "use")
                .filter_map(|d| {
                    d.attribute("href")
                        .or_else(|| d.attribute(("http://www.w3.org/1999/xlink", "href")))
                        .and_then(|h| h.strip_prefix('#'))
                        .map(str::to_owned)
                })
                .collect();
            adj.insert(id.to_owned(), refs);
        }
    }

    fn dfs(
        u: &str,
        adj: &HashMap<String, Vec<String>>,
        vis: &mut HashSet<String>,
        memo: &mut HashMap<String, usize>,
        limit: usize,
    ) -> (bool, usize) {
        if vis.contains(u) {
            return (true, limit + 1);
        }
        if let Some(&cached) = memo.get(u) {
            return (false, cached);
        }
        vis.insert(u.to_owned());
        let mut total = 1usize;
        if let Some(targets) = adj.get(u) {
            for t in targets {
                let (cyc, sub) = dfs(t, adj, vis, memo, limit);
                if cyc {
                    return (true, limit + 1);
                }
                total = total.saturating_add(sub);
            }
        }
        vis.remove(u);
        memo.insert(u.to_owned(), total);
        (false, total)
    }

    let (mut has_cycle, mut exceeds, mut memo) = (false, false, HashMap::new());
    for id in adj.keys() {
        let (cyc, count) = dfs(id, &adj, &mut HashSet::new(), &mut memo, max_expanded_nodes);
        has_cycle |= cyc;
        exceeds |= count > max_expanded_nodes;
    }
    Ok((has_cycle, exceeds))
}

/// Scans numeric SVG geometry attributes for non-finite or oversized (`|v| > max_abs`) coordinates.
pub fn scan_svg_coordinate_anomalies(
    svg: &str,
    max_abs: f64,
) -> Result<Vec<String>, roxmltree::Error> {
    let doc = roxmltree::Document::parse(svg)?;
    let mut anomalies = Vec::new();
    let numeric_attrs = [
        "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry", "x1", "y1", "x2", "y2",
    ];
    let bad_num = |raw: &str| {
        raw.parse::<f64>()
            .map_or(true, |v| !v.is_finite() || v.abs() > max_abs)
    };
    for node in doc.descendants().filter(|n| n.is_element()) {
        for attr in node.attributes() {
            let name = attr.name();
            if numeric_attrs.contains(&name) {
                let raw = attr.value().trim();
                if bad_num(raw) {
                    anomalies.push(format!("{name}={raw}"));
                }
            } else if name == "viewBox" {
                for tok in attr
                    .value()
                    .split(|c: char| c.is_whitespace() || c == ',')
                    .filter(|t| !t.is_empty())
                {
                    if bad_num(tok) {
                        anomalies.push(format!("{name}:{tok}"));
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

/// Deterministic SVG canonicalizer: sorts attributes alphabetically and normalizes whitespace.
pub fn canonicalize_svg(svg: &str) -> Result<String, roxmltree::Error> {
    let doc = roxmltree::Document::parse(svg)?;
    let esc_txt = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    fn write_node(
        node: roxmltree::Node<'_, '_>,
        is_root: bool,
        esc: &impl Fn(&str) -> String,
        out: &mut String,
    ) {
        if node.is_text() {
            let t = node.text().unwrap_or("").trim();
            if !t.is_empty() {
                out.push_str(&esc(t));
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
            out.push_str(&format!(" xmlns=\"{}\"", esc(ns).replace('"', "&quot;")));
        }
        let attrs: BTreeMap<&str, String> = node
            .attributes()
            .map(|a| {
                (
                    a.name(),
                    a.value().split_whitespace().collect::<Vec<_>>().join(" "),
                )
            })
            .collect();
        for (k, v) in attrs {
            out.push_str(&format!(" {k}=\"{}\"", esc(&v).replace('"', "&quot;")));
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
            write_node(child, false, esc, out);
        }
        out.push_str(&format!("</{tag}>"));
    }

    let mut out = String::new();
    write_node(doc.root_element(), true, &esc_txt, &mut out);
    Ok(out)
}

/// Tokenizes an SVG path `d` string into `(command_char, Vec<f64>)` pairs for grammar roundtrip.
pub fn tokenize_svg_path_d(d: &str) -> Vec<(char, Vec<f64>)> {
    let b = d.as_bytes();
    let skip_sep = |i: &mut usize| {
        while *i < b.len() && (b[*i].is_ascii_whitespace() || b[*i] == b',') {
            *i += 1;
        }
    };
    let (mut i, mut cmds) = (0usize, Vec::new());
    while i < b.len() {
        skip_sep(&mut i);
        if i >= b.len() {
            break;
        }
        if !b[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let cmd = b[i] as char;
        i += 1;
        let mut nums = Vec::new();
        loop {
            skip_sep(&mut i);
            if i >= b.len() || b[i].is_ascii_alphabetic() {
                break;
            }
            let start = i;
            if matches!(b[i], b'+' | b'-') {
                i += 1;
            }
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && matches!(b[i], b'e' | b'E') {
                i += 1;
                if i < b.len() && matches!(b[i], b'+' | b'-') {
                    i += 1;
                }
                while i < b.len() && b[i].is_ascii_digit() {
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
    }
    cmds
}

/// Builds an SVG document with `depth` nested `<g>` groups wrapping `inner`.
pub fn nested_groups_svg(depth: usize, root_attrs: &str, inner: &str, with_ids: bool) -> String {
    let mut svg = String::with_capacity(depth * 16 + root_attrs.len() + inner.len() + 64);
    svg.push_str("<svg xmlns=\"http://www.w3.org/2000/svg\"");
    if !root_attrs.is_empty() {
        svg.push(' ');
        svg.push_str(root_attrs);
    }
    svg.push('>');
    for i in 0..depth {
        if with_ids {
            svg.push_str(&format!("<g id=\"g{i}\">"));
        } else {
            svg.push_str("<g>");
        }
    }
    svg.push_str(inner);
    for _ in 0..depth {
        svg.push_str("</g>");
    }
    svg.push_str("</svg>");
    svg
}
