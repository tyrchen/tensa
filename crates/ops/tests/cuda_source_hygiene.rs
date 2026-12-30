//! Host-side static hygiene checks for embedded CUDA C++ kernel sources.
//!
//! Runs on every platform (including macOS without an NVIDIA GPU) to catch NVRTC compilation
//! regressions such as duplicate `__device__` helper definitions across `common.cuh` and `*.cu`
//! before code ever reaches Linux CUDA hardware.

use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

use tensa_core::CUDA_LAUNCH_PARAMS;

const CUDA_FILES: &[&str] = &[
    "cuda/common.cuh",
    "cuda/dense_bf16.cu",
    "cuda/nvfp_mxfp.cu",
    "cuda/kv_rot_4b.cu",
    "cuda/lowbit_ortho_moe.cu",
    "cuda/mamba2.cu",
    "cuda/moe_relu2_router.cu",
    "cuda/attn_nope.cu",
    "cuda/dense_f32.cu",
    "cuda/infer_quant_common.cu",
    "cuda/infer_attn_lora.cu",
    "cuda/paged_infer.cu",
    "cuda/audio_infer.cu",
    "cuda/train_bf16.cu",
    "cuda/qat_ste.cu",
    "cuda/seq_loss.cu",
    "cuda/seq_block.cu",
    "cuda/seq_block_bwd.cu",
    "cuda/optim_fused.cu",
    "cuda/distill_kl.cu",
    "cuda/moe_train.cu",
    "cuda/gemma4_bwd.cu",
    "cuda/mamba2_bwd.cu",
    "cuda/gdn_bwd.cu",
    "cuda/fp8_train.cu",
    "cuda/audio_train.cu",
    "cuda/vision_f32.cu",
    "cuda/vision_train_f32.cu",
    "cuda/vision_bf16_train.cu",
    "cuda/vision_bf16_train_sm90a.cu",
];

/// Extracts non-static top-level and namespace-level `__device__` / `__global__` /
/// `TENSA_KERNEL_BOUNDS` function names (qualified by enclosing `namespace` when applicable) from
/// a CUDA source file, ignoring comments and preprocessor lines.
fn extract_cuda_function_defs(src: &str) -> Vec<(String, usize)> {
    let mut defs = Vec::new();
    let mut in_block_comment = false;
    let mut brace_depth: usize = 0;
    let mut ns_stack: Vec<(String, usize)> = Vec::new();

    for (idx, raw_line) in src.lines().enumerate() {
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

        let trimmed = line.trim();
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
            && !trimmed.is_empty()
            && !trimmed.starts_with('#')
            && !trimmed.ends_with(';')
            && !trimmed.contains("static ")
            && (trimmed.contains("__device__")
                || trimmed.contains("__global__")
                || trimmed.contains("TENSA_KERNEL_BOUNDS("))
            && let Some(name) = parse_function_name(trimmed)
        {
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
            defs.push((qualified, idx + 1));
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

fn parse_function_name(sig: &str) -> Option<String> {
    // Handle `TENSA_KERNEL_BOUNDS(128, 4) kernel_name(` -> slice after closing paren of macro
    let search = if let Some(pos) = sig.find("TENSA_KERNEL_BOUNDS(") {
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
    // Ignore template/attribute keywords if any slipped through.
    if matches!(ident, "if" | "for" | "while" | "switch" | "return") {
        return None;
    }
    Some(ident.to_owned())
}

#[test]
#[allow(clippy::disallowed_methods)]
fn test_should_have_no_duplicate_cuda_device_or_kernel_definitions() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut seen: HashMap<String, (String, usize)> = HashMap::new();
    let mut duplicates = Vec::new();

    for rel in CUDA_FILES {
        let path = manifest_dir.join(rel);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for (name, line) in extract_cuda_function_defs(&src) {
            // Allow `namespace tensa_detail` or overloaded helpers only if not duplicated across
            // the unified `tensa_ops_kernels.cu` NVRTC translation unit.
            if let Some((prev_file, prev_line)) = seen.get(&name) {
                duplicates.push(format!(
                    "`{name}` defined in {rel}:{line} and {prev_file}:{prev_line}"
                ));
            } else {
                seen.insert(name, ((*rel).to_owned(), line));
            }
        }
    }

    assert!(
        duplicates.is_empty(),
        "Duplicate CUDA definitions will fail NVRTC compilation:\n  {}",
        duplicates.join("\n  ")
    );
    assert!(
        seen.len() >= 40,
        "sanity check: expected >= 40 CUDA kernels/helpers across bundle, found {}",
        seen.len()
    );
}

/// Hand-written kernels take their leading parameters from `TENSA_GRID_PARAM`; generated kernels
/// and the runtime take them from `CUDA_LAUNCH_PARAMS`.
#[test]
fn test_should_match_grid_param_macro_with_runtime_launch_abi() {
    let params = include_str!("../cuda/common.cuh")
        .lines()
        .find_map(|line| line.strip_prefix("#define TENSA_GRID_PARAM "));
    assert_eq!(params, Some(CUDA_LAUNCH_PARAMS.join(", ").as_str()));
}

/// Scalar thread-index helpers (`thread_index_in_threadgroup`, `thread_index_in_simdgroup`,
/// `simdgroup_index_in_threadgroup`) return `uint` in `common.cuh`, not `uint3`. Indexing
/// `.x`/`.y`/`.z` on them fails NVRTC compilation on CUDA GPUs.
#[test]
#[allow(clippy::disallowed_methods)]
fn test_should_not_index_scalar_thread_helpers_as_vectors() {
    const SCALAR_HELPERS: &[&str] = &[
        "thread_index_in_threadgroup().",
        "thread_index_in_simdgroup().",
        "simdgroup_index_in_threadgroup().",
    ];
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut violations = Vec::new();
    for rel in CUDA_FILES {
        let path = manifest_dir.join(rel);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for (idx, line) in src.lines().enumerate() {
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
#[allow(clippy::disallowed_methods)]
fn test_should_not_emit_empty_sm120a_stub_kernels() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut violations = Vec::new();
    for rel in CUDA_FILES {
        let path = manifest_dir.join(rel);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let mut brace_depth: usize = 0;
        let mut in_kernel_sig = false;
        let mut in_kernel_body = false;
        let mut kernel_name = String::new();
        for (idx, raw) in src.lines().enumerate() {
            let trimmed = raw.trim();
            if brace_depth == 0
                && !trimmed.starts_with("//")
                && (trimmed.contains("TENSA_KERNEL ") || trimmed.contains("TENSA_KERNEL_BOUNDS("))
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

/// Extracts top-level and namespace-level `struct <Name> {` definitions (qualified by enclosing
/// `namespace` when applicable) from a CUDA source file, ignoring comments and preprocessor lines.
fn extract_cuda_struct_defs(src: &str) -> Vec<(String, usize)> {
    let mut defs = Vec::new();
    let mut in_block_comment = false;
    let mut brace_depth: usize = 0;
    let mut ns_stack: Vec<(String, usize)> = Vec::new();

    for (idx, raw_line) in src.lines().enumerate() {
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

        let trimmed = line.trim();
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
            defs.push((qualified, idx + 1));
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

/// Every `.cu`/`.cuh` file under `crates/ops/cuda/` is compiled into the unified NVRTC bundle and
/// must be listed in `CUDA_FILES` so static hygiene checks never miss newly added files.
#[test]
#[allow(clippy::disallowed_methods)]
fn test_should_cover_all_cuda_sources_in_hygiene_list() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cuda_dir = manifest_dir.join("cuda");
    let listed: BTreeSet<String> = CUDA_FILES.iter().map(|s| (*s).to_owned()).collect();
    let mut on_disk = BTreeSet::new();
    for entry in std::fs::read_dir(&cuda_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", cuda_dir.display()))
    {
        let entry = entry.unwrap_or_else(|e| panic!("failed to read cuda dir entry: {e}"));
        let path = entry.path();
        if path.is_file()
            && matches!(
                path.extension().and_then(|s| s.to_str()),
                Some("cu" | "cuh")
            )
            && let Some(name) = path.file_name().and_then(|s| s.to_str())
        {
            on_disk.insert(format!("cuda/{name}"));
        }
    }
    assert_eq!(
        listed, on_disk,
        "CUDA_FILES in cuda_source_hygiene.rs must match crates/ops/cuda/*.{{cu,cuh}}"
    );
}

/// Duplicate top-level `struct` definitions across `common.cuh` and `*.cu` files concatenated into
/// `tensa_ops_kernels.cu` fail NVRTC compilation with `class "..." has already been defined`.
#[test]
#[allow(clippy::disallowed_methods)]
fn test_should_have_no_duplicate_cuda_struct_definitions() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut seen: HashMap<String, (String, usize)> = HashMap::new();
    let mut duplicates = Vec::new();

    for rel in CUDA_FILES {
        let path = manifest_dir.join(rel);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for (name, line) in extract_cuda_struct_defs(&src) {
            if let Some((prev_file, prev_line)) = seen.get(&name) {
                duplicates.push(format!(
                    "`struct {name}` defined in {rel}:{line} and {prev_file}:{prev_line}"
                ));
            } else {
                seen.insert(name, ((*rel).to_owned(), line));
            }
        }
    }

    assert!(
        duplicates.is_empty(),
        "Duplicate CUDA struct definitions will fail NVRTC compilation:\n  {}",
        duplicates.join("\n  ")
    );
    assert!(
        seen.len() >= 20,
        "sanity check: expected >= 20 CUDA structs across bundle, found {}",
        seen.len()
    );
}
