//! Shared workspace CUDA source bundle discovery for static hygiene and offline NVRTC compile
//! integration tests.
#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::{
    collections::BTreeSet,
    path::{Component, Path, PathBuf},
};

/// Discovered `CudaSourceBundle` definition from a Rust source file in the workspace.
#[derive(Debug, Clone)]
pub struct WorkspaceCudaBundle {
    /// NVRTC program name (e.g. `"acemusic_kernels.cu"`).
    pub name: String,
    /// Workspace-relative path of the `.rs` file defining the bundle.
    pub declaring_file: String,
    /// Prelude filename stripped from `#include "<prelude_name>"` lines.
    pub prelude_name: String,
    /// Workspace-relative path of the prelude header (e.g. `"crates/ops/cuda/common.cuh"`).
    pub prelude_rel_path: String,
    /// Ordered list of `(source_name, workspace_relative_path)` pairs matching `sources: &[...]`.
    pub sources: Vec<(String, String)>,
}

impl WorkspaceCudaBundle {
    /// Assembles the exact single-translation-unit CUDA C++ string passed to NVRTC, matching
    /// [`tensa_core::CudaSourceBundle::translation_unit`] byte-for-byte.
    #[allow(clippy::disallowed_methods)]
    pub fn assemble_translation_unit(&self, root: &Path) -> String {
        let prelude_src = read_file_strict(&root.join(&self.prelude_rel_path));
        let loaded_sources: Vec<(&str, String)> = self
            .sources
            .iter()
            .map(|(name, rel)| (name.as_str(), read_file_strict(&root.join(rel))))
            .collect();

        let total_bytes: usize = loaded_sources
            .iter()
            .fold(prelude_src.len(), |acc, (_, s)| acc.saturating_add(s.len()));
        let include_directive = format!("#include \"{}\"", self.prelude_name);
        let mut unit = String::with_capacity(total_bytes.saturating_add(loaded_sources.len() * 64));

        if !prelude_src.is_empty() {
            unit.push_str("#line 1 \"");
            unit.push_str(&self.prelude_name);
            unit.push_str("\"\n");
            unit.push_str(&prelude_src);
        }
        for (name, src) in &loaded_sources {
            unit.push_str("\n#line 1 \"");
            unit.push_str(name);
            unit.push_str("\"\n");
            for line in src.lines() {
                if !self.prelude_name.is_empty() && line.trim() == include_directive {
                    unit.push('\n');
                } else {
                    unit.push_str(line);
                    unit.push('\n');
                }
            }
        }
        unit
    }
}

/// Returns the workspace root directory (`crates/ops` -> repo root).
pub fn workspace_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| {
            panic!(
                "failed to resolve workspace root from CARGO_MANIFEST_DIR={}",
                manifest_dir.display()
            )
        })
}

/// Reads a UTF-8 file or panics with an actionable path error.
#[allow(clippy::disallowed_methods)]
pub fn read_file_strict(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

/// Returns `(all_cu_rel_paths, all_cuh_rel_paths)` across `crates/` and `models/`.
#[allow(clippy::disallowed_methods)]
pub fn list_all_workspace_cuda_files(root: &Path) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut cu_files = BTreeSet::new();
    let mut cuh_files = BTreeSet::new();
    for top in ["crates", "models"] {
        let dir = root.join(top);
        if dir.is_dir() {
            walk_files(&dir, &mut |path| {
                if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                    let rel = to_rel_posix(root, path);
                    if ext == "cu" {
                        cu_files.insert(rel);
                    } else if ext == "cuh" {
                        cuh_files.insert(rel);
                    }
                }
            });
        }
    }
    (cu_files, cuh_files)
}

/// Discovers every production `CudaSourceBundle { ... };` definition under `crates/` and
/// `models/`, returning them sorted deterministically by bundle name.
#[allow(clippy::disallowed_methods)]
pub fn discover_workspace_cuda_bundles(root: &Path) -> Vec<WorkspaceCudaBundle> {
    let mut bundles = Vec::new();
    for top in ["crates", "models"] {
        let dir = root.join(top);
        if !dir.is_dir() {
            continue;
        }
        walk_files(&dir, &mut |path| {
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                return;
            }
            let rel = to_rel_posix(root, path);
            if rel == "crates/core/src/bundles.rs"
                || rel.contains("/tests/")
                || rel.ends_with("_test.rs")
            {
                return;
            }
            let src = read_file_strict(path);
            if !src.contains("CudaSourceBundle {") {
                return;
            }
            let Some(parent) = path.parent() else {
                return;
            };
            parse_bundles_in_rs(root, parent, &rel, &src, &mut bundles);
        });
    }
    bundles.sort_by(|a, b| a.name.cmp(&b.name));
    bundles
}

fn parse_bundles_in_rs(
    root: &Path,
    rs_dir: &Path,
    declaring_file: &str,
    src: &str,
    out: &mut Vec<WorkspaceCudaBundle>,
) {
    let needle = "CudaSourceBundle {";
    let mut cursor = 0usize;
    while let Some(rel_pos) = src[cursor..].find(needle) {
        let brace_start = cursor + rel_pos + needle.len() - 1;
        let Some(brace_end) = find_matching_brace(src, brace_start) else {
            panic!("unterminated CudaSourceBundle literal in {declaring_file}");
        };
        let body = &src[brace_start + 1..brace_end];
        cursor = brace_end + 1;

        // Skip struct definition itself (`pub name: &'static str,`).
        if body.contains("pub name:") {
            continue;
        }

        let name = extract_string_field(body, "name").unwrap_or_else(|| {
            panic!("missing `name` string field in CudaSourceBundle in {declaring_file}")
        });
        let prelude_name = extract_string_field(body, "prelude_name").unwrap_or_else(|| {
            panic!("missing `prelude_name` string field in CudaSourceBundle in {declaring_file}")
        });
        let prelude_expr = extract_raw_field(body, "prelude").unwrap_or_else(|| {
            panic!("missing `prelude` field in CudaSourceBundle in {declaring_file}")
        });
        let prelude_rel_path = resolve_prelude_path(root, rs_dir, declaring_file, &prelude_expr);
        let sources = extract_bundle_sources(root, rs_dir, declaring_file, body);
        assert!(
            !sources.is_empty(),
            "CudaSourceBundle `{name}` in {declaring_file} has zero source files"
        );

        out.push(WorkspaceCudaBundle {
            name,
            declaring_file: declaring_file.to_owned(),
            prelude_name,
            prelude_rel_path,
            sources,
        });
    }
}

fn find_matching_brace(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn extract_raw_field(body: &str, field: &str) -> Option<String> {
    let prefix = format!("{field}:");
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(&prefix) {
            let val = rest.trim().trim_end_matches(',').trim();
            if !val.is_empty() {
                return Some(val.to_owned());
            }
        }
    }
    None
}

fn extract_string_field(body: &str, field: &str) -> Option<String> {
    let raw = extract_raw_field(body, field)?;
    let start = raw.find('"')? + 1;
    let end = raw[start..].find('"')? + start;
    Some(raw[start..end].to_owned())
}

fn resolve_prelude_path(
    root: &Path,
    rs_dir: &Path,
    declaring_file: &str,
    prelude_expr: &str,
) -> String {
    if let Some(inner) = extract_include_str_arg(prelude_expr) {
        return normalize_rel_path(root, &rs_dir.join(inner));
    }
    if prelude_expr.contains("TENSA_CUDA_PRELUDE") {
        "crates/ops/cuda/common.cuh".to_owned()
    } else if prelude_expr.contains("CUDA_PRELUDE") {
        "models/qwen4/crates/backend/kernels/common.cuh".to_owned()
    } else {
        panic!(
            "unrecognized CudaSourceBundle prelude expression `{prelude_expr}` in \
             {declaring_file}; update cuda_test_support::resolve_prelude_path"
        );
    }
}

fn extract_bundle_sources(
    root: &Path,
    rs_dir: &Path,
    declaring_file: &str,
    body: &str,
) -> Vec<(String, String)> {
    let mut sources = Vec::new();
    let Some(sources_pos) = body.find("sources:") else {
        panic!("missing `sources:` field in CudaSourceBundle in {declaring_file}");
    };
    let slice = &body[sources_pos..];
    let mut cursor = 0usize;
    while let Some(inc_rel) = slice[cursor..].find("include_str!(") {
        let inc_abs = cursor + inc_rel;
        let Some(inc_arg) = extract_include_str_arg(&slice[inc_abs..]) else {
            panic!("malformed include_str!(...) in CudaSourceBundle in {declaring_file}");
        };
        // Find the preceding quoted filename in the `("filename.cu", include_str!(...))` tuple.
        let before = &slice[..inc_abs];
        let src_name = last_quoted_string(before).unwrap_or_else(|| {
            panic!("missing tuple filename before include_str!(\"{inc_arg}\") in {declaring_file}")
        });
        let rel_path = normalize_rel_path(root, &rs_dir.join(&inc_arg));
        sources.push((src_name, rel_path));
        cursor = inc_abs + "include_str!(".len() + inc_arg.len();
    }
    sources
}

fn extract_include_str_arg(s: &str) -> Option<String> {
    let start = s.find("include_str!(")? + "include_str!(".len();
    let after = &s[start..];
    let q1 = after.find('"')? + 1;
    let q2 = after[q1..].find('"')? + q1;
    Some(after[q1..q2].to_owned())
}

fn last_quoted_string(s: &str) -> Option<String> {
    let end = s.rfind('"')?;
    let start = s[..end].rfind('"')?;
    Some(s[start + 1..end].to_owned())
}

fn normalize_rel_path(root: &Path, path: &Path) -> String {
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    to_rel_posix(root, &normalized)
}

fn to_rel_posix(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

#[allow(clippy::disallowed_methods)]
fn walk_files(dir: &Path, f: &mut impl FnMut(&Path)) {
    let entries = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", dir.display()));
    for entry in entries {
        let entry =
            entry.unwrap_or_else(|e| panic!("failed to read entry in {}: {e}", dir.display()));
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(name, "target" | "vendors" | ".git" | "node_modules") {
                continue;
            }
            walk_files(&path, f);
        } else if path.is_file() {
            f(&path);
        }
    }
}
