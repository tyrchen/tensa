//! SVG extraction, XML well-formedness validation, and structural statistics.

use std::collections::BTreeMap;

use crate::core::{
    error::{CoreError, Result},
    types::SvgStats,
};

/// Extracts the first complete `<svg ...>...</svg>` document from raw model output.
///
/// # Errors
///
/// Returns [`CoreError::IncompleteSvg`] if no complete `<svg>...</svg>` span exists.
pub fn extract_svg(raw: &str) -> Result<String> {
    let start = raw.find("<svg").ok_or(CoreError::IncompleteSvg)?;
    // Ensure `<svg` is followed by whitespace, `>`, or `/` (word boundary).
    let after = raw.as_bytes().get(start + 4).copied();
    if !matches!(after, Some(b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/')) {
        return Err(CoreError::IncompleteSvg);
    }
    let tail = &raw[start..];
    let end_rel = tail.find("</svg>").ok_or(CoreError::IncompleteSvg)?;
    Ok(tail[..end_rel + "</svg>".len()].to_owned())
}

/// Validates that `svg` is well-formed XML with an `<svg>` root element and collects element stats.
///
/// # Errors
///
/// Returns [`CoreError::InvalidSvgXml`] if XML parsing fails or the root element is not `<svg>`.
pub fn validate_and_analyze_svg(svg: &str) -> Result<SvgStats> {
    let doc =
        roxmltree::Document::parse(svg).map_err(|err| CoreError::InvalidSvgXml(err.to_string()))?;
    let root = doc.root_element();
    if root.tag_name().name() != "svg" {
        return Err(CoreError::InvalidSvgXml(format!(
            "expected <svg> root element, found <{}>",
            root.tag_name().name()
        )));
    }

    let mut tag_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_elements = 0usize;
    for node in doc.descendants() {
        if node.is_element() {
            total_elements += 1;
            *tag_counts
                .entry(node.tag_name().name().to_owned())
                .or_insert(0) += 1;
        }
    }

    Ok(SvgStats {
        bytes: svg.len(),
        total_elements,
        tag_counts,
        view_box: root.attribute("viewBox").map(ToOwned::to_owned),
        width: root.attribute("width").map(ToOwned::to_owned),
        height: root.attribute("height").map(ToOwned::to_owned),
    })
}

/// Convenience helper that extracts `<svg>...</svg>` from raw output and validates its XML.
///
/// # Errors
///
/// Propagates [`CoreError::IncompleteSvg`] or [`CoreError::InvalidSvgXml`].
pub fn extract_and_validate_svg(raw: &str) -> Result<(String, SvgStats)> {
    let svg = extract_svg(raw)?;
    let stats = validate_and_analyze_svg(&svg)?;
    Ok((svg, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_counts_svg_elements() {
        let raw = r#"prefix noise
<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <defs><linearGradient id="g"><stop offset="0"/></linearGradient></defs>
  <g id="main"><rect x="0" y="0" width="10" height="10"/><path d="M0 0L10 10"/></g>
</svg> trailing"#;
        let (svg, stats) = extract_and_validate_svg(raw).expect("valid svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.ends_with("</svg>"));
        assert_eq!(stats.total_elements, 7);
        assert_eq!(stats.tag_counts.get("rect"), Some(&1));
        assert_eq!(stats.view_box.as_deref(), Some("0 0 1024 1024"));
    }

    #[test]
    fn rejects_incomplete_svg() {
        assert!(matches!(
            extract_svg("<svg><rect/>"),
            Err(CoreError::IncompleteSvg)
        ));
    }
}
