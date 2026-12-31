//! Host-side static hygiene checks for embedded CUDA C++ kernel sources across the entire
//! workspace (`crates/**/cuda/*.cu` and `models/**/cuda/*.cu` / `models/**/kernels/*.cu`).
//!
//! Runs on every platform (including macOS without an NVIDIA GPU) in <1s to catch NVRTC
//! compilation regressions such as:
//! - Calling grid-position macros (`threadgroup_position_in_grid()`, `thread_position_in_grid()`,
//!   `tensa_block_offset`, etc.) inside non-`__global__` `__device__` helpers where the kernel ABI
//!   parameter `tensa_block_offset` / `q4_block_offset` is not in scope.
//! - Duplicate `__device__` helper, kernel, or `struct` definitions within any NVRTC bundle.
//! - Scalar thread helpers indexed as vectors (`.x`/`.y`/`.z`).
//! - Architecture-gated SM120a kernels guarded inside the body (emitting empty no-op stubs).
//! - Unbundled `.cu`/`.cuh` files omitted from every `CudaSourceBundle`.
#![forbid(unsafe_code)]

mod cuda_test_support;

use std::collections::{BTreeSet, HashMap};

use cuda_test_support::{
    WorkspaceCudaBundle, discover_workspace_cuda_bundles, list_all_workspace_cuda_files,
    read_file_strict, workspace_root,
};
use tensa_core::CUDA_LAUNCH_PARAMS;

/// Grid-position macros and hidden ABI parameters that only exist inside `__global__` kernels
/// (or `__device__` helpers that explicitly accept `TENSA_GRID_PARAM` / `Q4_GRID_PARAM`).
const FORBIDDEN_IN_DEVICE_HELPERS: &[&str] = &[
    "threadgroup_position_in_grid",
    "thread_position_in_grid",
    "threads_per_grid",
    "threadgroups_per_grid",
    "tensa_in_grid",
    "q4_in_grid",
    "tensa_block_offset",
    "q4_block_offset",
    "tensa_threads_per_grid",
    "q4_threads_per_grid",
];

/// Tokens in a `__device__` function's parameter list that explicitly bring the grid ABI
/// parameters into scope.
const EXPLICIT_GRID_PARAM_TOKENS: &[&str] = &[
    "TENSA_GRID_PARAM",
    "Q4_GRID_PARAM",
    "tensa_block_offset",
    "q4_block_offset",
    "tensa_threads_per_grid",
    "q4_threads_per_grid",
];

/// Strips C/C++ line comments (`//`) and block comments (`/* ... */`) while preserving line count
/// (1-to-1 line correspondence with the original source for diagnostics).
fn strip_comments(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_block_comment = false;

    for raw_line in src.lines() {
        let mut line = String::with_capacity(raw_line.len());
        let bytes = raw_line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if in_block_comment {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
            } else {
                line.push(bytes[i] as char);
                i += 1;
            }
        }
        out.push(line);
    }
    out
}

/// Returns `true` if `haystack` contains `ident` as a standalone C++ identifier token.
fn contains_identifier(haystack: &str, ident: &str) -> bool {
    let bytes = haystack.as_bytes();
    let pat = ident.as_bytes();
    if pat.is_empty() || bytes.len() < pat.len() {
        return false;
    }
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut pos = 0usize;
    while let Some(rel) = haystack[pos..].find(ident) {
        let start = pos + rel;
        let end = start + pat.len();
        let left_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        pos = start + 1;
    }
    false
}

/// Preprocessor `#if` branch path for mutual-exclusion checks: each entry is `(if_id, branch_idx)`.
type BranchPath = Vec<(usize, usize)>;

fn are_mutually_exclusive(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    a.iter()
        .any(|(id_a, br_a)| b.iter().any(|(id_b, br_b)| id_a == id_b && br_a != br_b))
}

fn update_preprocessor_branch(
    trimmed: &str,
    next_if_id: &mut usize,
    branch_stack: &mut BranchPath,
) {
    let Some(after_hash) = trimmed.strip_prefix('#') else {
        return;
    };
    let directive = after_hash
        .trim_start()
        .split(|c: char| !c.is_ascii_alphabetic())
        .next()
        .unwrap_or("");
    match directive {
        "if" | "ifdef" | "ifndef" => {
            let id = *next_if_id;
            *next_if_id += 1;
            branch_stack.push((id, 0));
        }
        "elif" | "else" => {
            if let Some((_, branch)) = branch_stack.last_mut() {
                *branch += 1;
            }
        }
        "endif" => {
            branch_stack.pop();
        }
        _ => {}
    }
}

fn parse_function_name(sig: &str) -> Option<String> {
    let search = if let Some(pos) = sig.find("TENSA_KERNEL_BOUNDS(") {
        let rest = &sig[pos..];
        let close = rest.find(')')?;
        &rest[close + 1..]
    } else if let Some(pos) = sig.find("Q4_KERNEL_BOUNDS(") {
        let rest = &sig[pos..];
        let close = rest.find(')')?;
        &rest[close + 1..]
    } else if let Some(pos) = sig.find("__launch_bounds__(") {
        let rest = &sig[pos..];
        let close = rest.find(')')?;
        &rest[close + 1..]
    } else {
        sig
    };

    let open_paren = search.find('(')?;
    let before = search[..open_paren].trim();
    let ident = before
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .rfind(|s| !s.is_empty())?;
    if matches!(ident, "if" | "for" | "while" | "switch" | "return") {
        return None;
    }
    Some(ident.to_owned())
}

#[derive(Debug, Clone)]
struct ExtractedDef {
    name: String,
    line: usize,
    branch: BranchPath,
}

/// Extracts non-static top-level and namespace-level `__device__` / `__global__` /
/// `TENSA_KERNEL_BOUNDS` / `Q4_KERNEL_BOUNDS` function definitions (skipping `#define` macro
/// continuations and forward declarations).
fn extract_cuda_function_defs(src: &str) -> Vec<ExtractedDef> {
    let mut defs = Vec::new();
    let mut brace_depth: usize = 0;
    let mut ns_stack: Vec<(String, usize)> = Vec::new();
    let mut branch_stack: BranchPath = Vec::new();
    let mut next_if_id: usize = 1;
    let mut in_macro_continuation = false;
    let mut pending_sig: Option<(String, usize, BranchPath)> = None;

    for (idx, line) in strip_comments(src).into_iter().enumerate() {
        let trimmed = line.trim();
        let line_no = idx + 1;

        if in_macro_continuation {
            in_macro_continuation = trimmed.ends_with('\\');
            continue;
        }
        if trimmed.starts_with('#') {
            update_preprocessor_branch(trimmed, &mut next_if_id, &mut branch_stack);
            in_macro_continuation = trimmed.ends_with('\\');
            continue;
        }

        let at_decl_scope = brace_depth == ns_stack.len();

        if at_decl_scope
            && pending_sig.is_none()
            && let Some(rest) = trimmed.strip_prefix("namespace ")
            && trimmed.contains('{')
        {
            let ns_name = rest
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .find(|s| !s.is_empty())
                .unwrap_or("anon");
            ns_stack.push((ns_name.to_owned(), brace_depth + 1));
        } else if at_decl_scope
            && pending_sig.is_none()
            && !trimmed.is_empty()
            && !trimmed.contains("static ")
            && (trimmed.contains("__device__")
                || trimmed.contains("__global__")
                || trimmed.contains("TENSA_KERNEL_BOUNDS(")
                || trimmed.contains("Q4_KERNEL_BOUNDS("))
        {
            pending_sig = Some((trimmed.to_owned(), line_no, branch_stack.clone()));
        } else if let Some((ref mut buf, _, _)) = pending_sig {
            buf.push(' ');
            buf.push_str(trimmed);
        }

        if let Some((buf, start_line, branch)) = pending_sig.take() {
            if let Some(brace_pos) = buf.find('{') {
                let header = &buf[..brace_pos];
                if let Some(name) = parse_function_name(header) {
                    let qualified = if ns_stack.is_empty() {
                        name
                    } else {
                        let prefix = ns_stack
                            .iter()
                            .map(|(n, _)| n.as_str())
                            .collect::<Vec<_>>()
                            .join("::");
                        format!("{prefix}::{name}")
                    };
                    defs.push(ExtractedDef {
                        name: qualified,
                        line: start_line,
                        branch,
                    });
                }
            } else if !buf.contains(';') {
                pending_sig = Some((buf, start_line, branch));
            }
        }

        for ch in trimmed.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                    while ns_stack.last().is_some_and(|(_, d)| brace_depth < *d) {
                        ns_stack.pop();
                    }
                }
                _ => {}
            }
        }
    }
    defs
}

/// Extracts top-level and namespace-level `struct <Name> {` definitions (qualified by enclosing
/// `namespace` when applicable) from a CUDA source file, ignoring comments and preprocessor lines.
fn extract_cuda_struct_defs(src: &str) -> Vec<ExtractedDef> {
    let mut defs = Vec::new();
    let mut brace_depth: usize = 0;
    let mut ns_stack: Vec<(String, usize)> = Vec::new();
    let mut branch_stack: BranchPath = Vec::new();
    let mut next_if_id: usize = 1;
    let mut in_macro_continuation = false;

    for (idx, line) in strip_comments(src).into_iter().enumerate() {
        let trimmed = line.trim();
        let line_no = idx + 1;

        if in_macro_continuation {
            in_macro_continuation = trimmed.ends_with('\\');
            continue;
        }
        if trimmed.starts_with('#') {
            update_preprocessor_branch(trimmed, &mut next_if_id, &mut branch_stack);
            in_macro_continuation = trimmed.ends_with('\\');
            continue;
        }

        let at_decl_scope = brace_depth == ns_stack.len();

        if at_decl_scope
            && let Some(rest) = trimmed.strip_prefix("namespace ")
            && trimmed.contains('{')
        {
            let ns_name = rest
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .find(|s| !s.is_empty())
                .unwrap_or("anon");
            ns_stack.push((ns_name.to_owned(), brace_depth + 1));
        } else if at_decl_scope
            && let Some(rest) = trimmed.strip_prefix("struct ")
            && trimmed.contains('{')
            && let Some(name) = rest
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .find(|s| !s.is_empty())
        {
            let qualified = if ns_stack.is_empty() {
                name.to_owned()
            } else {
                let prefix = ns_stack
                    .iter()
                    .map(|(n, _)| n.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                format!("{prefix}::{name}")
            };
            defs.push(ExtractedDef {
                name: qualified,
                line: line_no,
                branch: branch_stack.clone(),
            });
        }

        for ch in trimmed.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                    while ns_stack.last().is_some_and(|(_, d)| brace_depth < *d) {
                        ns_stack.pop();
                    }
                }
                _ => {}
            }
        }
    }
    defs
}

/// Scans a CUDA source file for any non-`__global__` `__device__` helper function whose body
/// references grid-position macros (`threadgroup_position_in_grid`, `thread_position_in_grid`,
/// `tensa_block_offset`, etc.) without explicitly accepting the grid ABI parameters in its
/// signature.
fn find_device_helper_grid_macro_violations(rel_path: &str, src: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let mut brace_depth: usize = 0;
    let mut ns_depths: Vec<usize> = Vec::new();
    let mut in_macro_continuation = false;

    let mut pending_sig: Option<(String, usize)> = None;
    let mut active_device: Option<(String, usize, usize, bool)> = None;

    for (idx, line) in strip_comments(src).into_iter().enumerate() {
        let trimmed = line.trim();
        let line_no = idx + 1;

        if in_macro_continuation {
            in_macro_continuation = trimmed.ends_with('\\');
            continue;
        }
        if trimmed.starts_with('#') {
            in_macro_continuation = trimmed.ends_with('\\');
            continue;
        }

        let at_decl_scope = brace_depth == ns_depths.len();

        if at_decl_scope && pending_sig.is_none() && active_device.is_none() {
            if trimmed.starts_with("namespace ") && trimmed.contains('{') {
                ns_depths.push(brace_depth + 1);
            } else if trimmed.contains("__device__")
                && !trimmed.contains("__global__")
                && !trimmed.contains("TENSA_KERNEL")
                && !trimmed.contains("Q4_KERNEL")
            {
                pending_sig = Some((trimmed.to_owned(), line_no));
            }
        } else if let Some((ref mut buf, _)) = pending_sig {
            buf.push(' ');
            buf.push_str(trimmed);
        }

        if let Some((buf, start_line)) = pending_sig.take() {
            if let Some(brace_pos) = buf.find('{') {
                let header = &buf[..brace_pos];
                if header.contains('(') && header.contains(')') {
                    let has_grid_param = EXPLICIT_GRID_PARAM_TOKENS
                        .iter()
                        .any(|tok| contains_identifier(header, tok));
                    let fn_name =
                        parse_function_name(header).unwrap_or_else(|| "<device_helper>".to_owned());
                    let body_depth = brace_depth + 1;
                    // Check any code appearing on the same line after `{`.
                    let after_brace = &buf[brace_pos + 1..];
                    if !has_grid_param {
                        for forbidden in FORBIDDEN_IN_DEVICE_HELPERS {
                            if contains_identifier(after_brace, forbidden) {
                                violations.push(format!(
                                    "{rel_path}:{line_no}: `__device__` helper `{fn_name}` \
                                     (defined at line {start_line}) uses `{forbidden}` without \
                                     accepting grid ABI parameters"
                                ));
                            }
                        }
                    }
                    active_device = Some((fn_name, start_line, body_depth, has_grid_param));
                }
            } else if !buf.contains(';') {
                pending_sig = Some((buf, start_line));
            }
        } else if let Some((ref fn_name, start_line, _, has_grid_param)) = active_device
            && !has_grid_param
        {
            for forbidden in FORBIDDEN_IN_DEVICE_HELPERS {
                if contains_identifier(trimmed, forbidden) {
                    violations.push(format!(
                        "{rel_path}:{line_no}: `__device__` helper `{fn_name}` (defined at line \
                         {start_line}) uses `{forbidden}` without accepting grid ABI parameters: \
                         `{trimmed}`"
                    ));
                }
            }
        }

        for ch in trimmed.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                    if let Some((_, _, body_depth, _)) = active_device
                        && brace_depth < body_depth
                    {
                        active_device = None;
                    }
                    while ns_depths.last().is_some_and(|d| brace_depth < *d) {
                        ns_depths.pop();
                    }
                }
                _ => {}
            }
        }
    }
    violations
}

fn bundle_all_files(bundle: &WorkspaceCudaBundle) -> Vec<String> {
    let mut files = Vec::with_capacity(1 + bundle.sources.len());
    files.push(bundle.prelude_rel_path.clone());
    for (_, rel) in &bundle.sources {
        files.push(rel.clone());
    }
    files
}

/// Every `.cu` and `.cuh` file across `crates/` and `models/` must belong to a discovered
/// `CudaSourceBundle` so neither static hygiene nor offline NVRTC compilation can miss new files.
#[test]
fn test_should_cover_all_cuda_sources_in_hygiene_list() {
    let root = workspace_root();
    let bundles = discover_workspace_cuda_bundles(&root);
    let (all_cu, all_cuh) = list_all_workspace_cuda_files(&root);

    assert!(
        bundles.len() >= 14,
        "expected >= 14 workspace CudaSourceBundles, found {}",
        bundles.len()
    );

    let mut covered_cu = BTreeSet::new();
    let mut covered_cuh = BTreeSet::new();
    for bundle in &bundles {
        covered_cuh.insert(bundle.prelude_rel_path.clone());
        for (_, rel) in &bundle.sources {
            covered_cu.insert(rel.clone());
        }
    }

    assert_eq!(
        covered_cu, all_cu,
        "Every workspace .cu file must be registered in a CudaSourceBundle"
    );
    assert_eq!(
        covered_cuh, all_cuh,
        "Every workspace .cuh prelude must be referenced by a CudaSourceBundle"
    );

    #[cfg(feature = "cuda")]
    {
        let ops_bundle = bundles
            .iter()
            .find(|b| b.name == "tensa_ops_kernels.cu")
            .unwrap_or_else(|| panic!("missing tensa_ops_kernels.cu in discovered bundles"));
        assert_eq!(
            ops_bundle.assemble_translation_unit(&root),
            tensa_ops::TENSA_OPS_CUDA_BUNDLE.translation_unit(),
            "dynamically assembled tensa_ops_kernels.cu translation unit must match runtime bundle"
        );
    }
}

/// Non-`__global__` `__device__` helper functions must NEVER call `threadgroup_position_in_grid`,
/// `thread_position_in_grid`, `threads_per_grid`, `tensa_in_grid`, or reference
/// `tensa_block_offset` / `q4_block_offset` directly unless explicitly passed as parameters.
///
/// Calling these macros inside `__device__` helpers compiles silently on macOS CI and fails NVRTC
/// on real CUDA hardware with `identifier "tensa_block_offset" is undefined`.
#[test]
fn test_should_forbid_grid_position_macros_in_device_helpers() {
    let root = workspace_root();
    let (all_cu, _) = list_all_workspace_cuda_files(&root);
    let mut violations = Vec::new();

    for rel in &all_cu {
        let src = read_file_strict(&root.join(rel));
        violations.extend(find_device_helper_grid_macro_violations(rel, &src));
    }

    assert!(
        violations.is_empty(),
        "__device__ helper calls grid-position macro without grid ABI parameters (will fail \
         NVRTC):\n  {}",
        violations.join("\n  ")
    );
}

/// Self-test verifying `find_device_helper_grid_macro_violations` catches buggy `__device__`
/// helpers (like the historical ace-music regression) while allowing valid parameter-passing.
#[test]
fn test_should_detect_synthetic_device_helper_grid_macro_bug() {
    let buggy = r#"
template <uint M>
__device__ __forceinline__ void bad_helper(const float* x, float* y) {
    const uint tgid = threadgroup_position_in_grid().x;
    y[tgid] = x[tgid];
}
"#;
    let found = find_device_helper_grid_macro_violations("synthetic_bug.cu", buggy);
    assert_eq!(
        found.len(),
        1,
        "expected synthetic violation, got: {found:?}"
    );
    assert!(found[0].contains("bad_helper"));
    assert!(found[0].contains("threadgroup_position_in_grid"));

    let valid = r#"
template <uint M>
__device__ __forceinline__ void good_helper(uint tgid, const float* x, float* y) {
    y[tgid] = x[tgid];
}
__device__ __forceinline__ void good_abi_helper(TENSA_GRID_PARAM, float* y) {
    const uint gid = thread_position_in_grid().x;
    y[gid] = 0.0f;
}
TENSA_KERNEL good_kernel(TENSA_GRID_PARAM, const float* x, float* y) {
    good_helper<2>(threadgroup_position_in_grid().x, x, y);
}
"#;
    let clean = find_device_helper_grid_macro_violations("synthetic_ok.cu", valid);
    assert!(
        clean.is_empty(),
        "expected zero violations for valid helpers, got: {clean:?}"
    );
}

/// Duplicate non-static `__device__` / `__global__` definitions within any workspace CUDA bundle
/// fail NVRTC compilation.
#[test]
fn test_should_have_no_duplicate_cuda_device_or_kernel_definitions() {
    let root = workspace_root();
    let bundles = discover_workspace_cuda_bundles(&root);
    let mut duplicates = Vec::new();
    let mut total_defs = 0usize;

    for bundle in &bundles {
        let mut seen: HashMap<String, Vec<(String, usize, BranchPath)>> = HashMap::new();
        for rel in bundle_all_files(bundle) {
            let src = read_file_strict(&root.join(&rel));
            for def in extract_cuda_function_defs(&src) {
                total_defs += 1;
                let entries = seen.entry(def.name.clone()).or_default();
                for (prev_file, prev_line, prev_branch) in entries.iter() {
                    let mutually_exclusive =
                        *prev_file == rel && are_mutually_exclusive(prev_branch, &def.branch);
                    if !mutually_exclusive {
                        duplicates.push(format!(
                            "[{}] `{}` defined in {rel}:{} and {prev_file}:{prev_line}",
                            bundle.name, def.name, def.line
                        ));
                    }
                }
                entries.push((rel.clone(), def.line, def.branch));
            }
        }
    }

    assert!(
        duplicates.is_empty(),
        "Duplicate CUDA definitions will fail NVRTC compilation:\n  {}",
        duplicates.join("\n  ")
    );
    assert!(
        total_defs >= 100,
        "sanity check: expected >= 100 CUDA kernels/helpers across all workspace bundles, found \
         {total_defs}"
    );
}

/// Hand-written kernels take their leading parameters from `TENSA_GRID_PARAM` (and `Q4_GRID_PARAM`
/// in `qwen4`/`fish-realtime`); generated kernels and the runtime take them from
/// `CUDA_LAUNCH_PARAMS`.
#[test]
fn test_should_match_grid_param_macro_with_runtime_launch_abi() {
    let params = include_str!("../cuda/common.cuh")
        .lines()
        .find_map(|line| line.strip_prefix("#define TENSA_GRID_PARAM "));
    assert_eq!(params, Some(CUDA_LAUNCH_PARAMS.join(", ").as_str()));

    let root = workspace_root();
    let q4_common = read_file_strict(&root.join("models/qwen4/crates/backend/kernels/common.cuh"));
    let q4_params = q4_common
        .lines()
        .find_map(|line| line.strip_prefix("#define Q4_GRID_PARAM "));
    let expected_q4 = CUDA_LAUNCH_PARAMS
        .iter()
        .map(|p| p.replace("tensa_", "q4_"))
        .collect::<Vec<_>>()
        .join(", ");
    assert_eq!(q4_params, Some(expected_q4.as_str()));
}

/// Scalar thread-index helpers (`thread_index_in_threadgroup`, `thread_index_in_simdgroup`,
/// `simdgroup_index_in_threadgroup`) return `uint` in `common.cuh`, not `uint3`. Indexing
/// `.x`/`.y`/`.z` on them fails NVRTC compilation on CUDA GPUs.
#[test]
fn test_should_not_index_scalar_thread_helpers_as_vectors() {
    const SCALAR_HELPERS: &[&str] = &[
        "thread_index_in_threadgroup().",
        "thread_index_in_simdgroup().",
        "simdgroup_index_in_threadgroup().",
    ];
    let root = workspace_root();
    let (all_cu, all_cuh) = list_all_workspace_cuda_files(&root);
    let mut violations = Vec::new();
    for rel in all_cu.iter().chain(all_cuh.iter()) {
        let src = read_file_strict(&root.join(rel));
        for (idx, line) in strip_comments(&src).into_iter().enumerate() {
            for pat in SCALAR_HELPERS {
                if line.contains(pat) {
                    violations.push(format!("{rel}:{}: `{}`", idx + 1, line.trim()));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "Scalar CUDA thread helper indexed as vector (will fail NVRTC):\n  {}",
        violations.join("\n  ")
    );
}

/// Architecture-gated SM120a-only kernels must wrap the entire `TENSA_KERNEL` /
/// `TENSA_KERNEL_BOUNDS` declaration in `#if defined(TENSA_CUDA_SM120A)` rather than guarding
/// inside the function body, so SM80/SM89/SM90 PTX never exports an empty no-op stub that
/// `lib.kernel(...)` could resolve and silently dispatch.
#[test]
fn test_should_not_emit_empty_sm120a_stub_kernels() {
    let root = workspace_root();
    let (all_cu, _) = list_all_workspace_cuda_files(&root);
    let mut violations = Vec::new();

    for rel in &all_cu {
        let src = read_file_strict(&root.join(rel));
        let mut brace_depth: usize = 0;
        let mut in_kernel_sig = false;
        let mut in_kernel_body = false;
        let mut kernel_name = String::new();
        for (idx, raw) in strip_comments(&src).into_iter().enumerate() {
            let trimmed = raw.trim();
            if brace_depth == 0
                && !trimmed.starts_with('#')
                && (trimmed.contains("TENSA_KERNEL ")
                    || trimmed.contains("TENSA_KERNEL_BOUNDS(")
                    || trimmed.contains("Q4_KERNEL ")
                    || trimmed.contains("Q4_KERNEL_BOUNDS("))
            {
                in_kernel_sig = true;
                kernel_name =
                    parse_function_name(trimmed).unwrap_or_else(|| "<unknown>".to_owned());
            }
            if in_kernel_body && trimmed.starts_with("#if") && trimmed.contains("TENSA_CUDA_SM120A")
            {
                violations.push(format!(
                    "{rel}:{}: kernel `{kernel_name}` guards TENSA_CUDA_SM120A inside its body \
                     (would emit empty no-op stub on SM80/SM89/SM90)",
                    idx + 1
                ));
            }
            for ch in trimmed.chars() {
                match ch {
                    '{' => {
                        if brace_depth == 0 && in_kernel_sig {
                            in_kernel_body = true;
                            in_kernel_sig = false;
                        }
                        brace_depth += 1;
                    }
                    '}' => {
                        brace_depth = brace_depth.saturating_sub(1);
                        if brace_depth == 0 {
                            in_kernel_body = false;
                            in_kernel_sig = false;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "SM120a-only CUDA kernels must guard their entire declaration:\n  {}",
        violations.join("\n  ")
    );
}

/// Duplicate top-level `struct` definitions within any workspace CUDA bundle fail NVRTC
/// compilation with `class "..." has already been defined`.
#[test]
fn test_should_have_no_duplicate_cuda_struct_definitions() {
    let root = workspace_root();
    let bundles = discover_workspace_cuda_bundles(&root);
    let mut duplicates = Vec::new();
    let mut total_structs = 0usize;

    for bundle in &bundles {
        let mut seen: HashMap<String, Vec<(String, usize, BranchPath)>> = HashMap::new();
        for rel in bundle_all_files(bundle) {
            let src = read_file_strict(&root.join(&rel));
            for def in extract_cuda_struct_defs(&src) {
                total_structs += 1;
                let entries = seen.entry(def.name.clone()).or_default();
                for (prev_file, prev_line, prev_branch) in entries.iter() {
                    let mutually_exclusive =
                        *prev_file == rel && are_mutually_exclusive(prev_branch, &def.branch);
                    if !mutually_exclusive {
                        duplicates.push(format!(
                            "[{}] `struct {}` defined in {rel}:{} and {prev_file}:{prev_line}",
                            bundle.name, def.name, def.line
                        ));
                    }
                }
                entries.push((rel.clone(), def.line, def.branch));
            }
        }
    }

    assert!(
        duplicates.is_empty(),
        "Duplicate CUDA struct definitions will fail NVRTC compilation:\n  {}",
        duplicates.join("\n  ")
    );
    assert!(
        total_structs >= 40,
        "sanity check: expected >= 40 CUDA structs across all workspace bundles, found \
         {total_structs}"
    );
}
