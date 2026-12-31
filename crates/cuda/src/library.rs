//! Generic NVRTC compilation of [`tensa_core::CudaSourceBundle`] kernel libraries
//! (`clade:RFC-109`, `clade:DES-439`), with content-addressed on-disk PTX caching.

use std::{path::PathBuf, sync::OnceLock};

use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use tensa_core::{BackendError, CudaSourceBundle, Result};

fn arch_tag(major: i32, minor: i32) -> String {
    if (major, minor) == (9, 0) {
        "sm90a".to_owned()
    } else if (major, minor) == (12, 0) {
        "sm120a".to_owned()
    } else {
        format!("sm{major}{minor}")
    }
}

/// Computes a 128-bit FNV-1a-style content fingerprint (two independent 64-bit hashes) over
/// `source`, compute capability `(major, minor)`, and compiler flags.
fn ptx_cache_key(name: &str, source: &str, major: i32, minor: i32) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0xaf63_dc4c_8601_ec8c;
    for &b in source.as_bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b);
    }
    let len = source.len();
    let tag = arch_tag(major, minor);
    format!("{name}_{tag}_{len}_{h1:016x}{h2:016x}.ptx")
}

fn ptx_cache_dir() -> Option<PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if let Ok(v) = std::env::var("TENSA_CUDA_CACHE_DIR") {
            let trimmed = v.trim();
            if trimmed.is_empty() || trimmed == "0" {
                return None;
            }
            return Some(PathBuf::from(trimmed));
        }
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
            && !xdg.trim().is_empty()
        {
            return Some(PathBuf::from(xdg).join("tensa").join("ptx"));
        }
        std::env::var("HOME")
            .ok()
            .filter(|h| !h.trim().is_empty())
            .map(|h| PathBuf::from(h).join(".cache").join("tensa").join("ptx"))
    })
    .clone()
}

fn compile_nvrtc_options(major: i32, minor: i32) -> Vec<String> {
    if (major, minor) == (9, 0) {
        vec![
            "--gpu-architecture=compute_90a".to_owned(),
            "-DTENSA_CUDA_SM90A=1".to_owned(),
            "--std=c++17".to_owned(),
        ]
    } else if (major, minor) == (12, 0) {
        vec![
            "--gpu-architecture=compute_120a".to_owned(),
            "-DTENSA_CUDA_SM120A=1".to_owned(),
            "--std=c++17".to_owned(),
        ]
    } else {
        vec![
            format!("--gpu-architecture=compute_{major}{minor}"),
            "--std=c++17".to_owned(),
        ]
    }
}

fn compile_uncached(
    name: &str,
    source: &str,
    major: i32,
    minor: i32,
    allow_sm120_fallback: bool,
) -> Result<Ptx> {
    let opts = CompileOptions {
        options: compile_nvrtc_options(major, minor),
        name: Some(name.to_owned()),
        ..CompileOptions::default()
    };
    match compile_ptx_with_opts(source, opts) {
        Ok(ptx) => Ok(ptx),
        Err(first_err) if allow_sm120_fallback && (major, minor) == (12, 0) => {
            // Older NVRTC toolkits may reject `compute_120a`; gracefully fall back to
            // `compute_120`.
            tracing::warn!(
                library = name,
                error = %first_err,
                "NVRTC compute_120a failed; retrying with compute_120"
            );
            let fallback_opts = CompileOptions {
                options: vec![
                    format!("--gpu-architecture=compute_{major}{minor}"),
                    "--std=c++17".to_owned(),
                ],
                name: Some(name.to_owned()),
                ..CompileOptions::default()
            };
            compile_ptx_with_opts(source, fallback_opts).map_err(|err| BackendError::Pipeline {
                name: name.to_owned(),
                reason: format!("NVRTC compilation failed: {err}"),
            })
        }
        Err(err) => Err(BackendError::Pipeline {
            name: name.to_owned(),
            reason: format!("NVRTC compilation failed: {err}"),
        }),
    }
}

#[allow(clippy::disallowed_methods)] // Synchronous GPU module compile path (not an async runtime).
fn compile_cached(name: &str, source: &str, major: i32, minor: i32) -> Result<Ptx> {
    let cache_path = ptx_cache_dir().map(|d| d.join(ptx_cache_key(name, source, major, minor)));
    if let Some(ref path) = cache_path
        && let Ok(cached_ptx) = std::fs::read_to_string(path)
        && !cached_ptx.is_empty()
    {
        tracing::debug!(library = name, path = %path.display(), "loaded cached CUDA PTX");
        return Ok(Ptx::from_src(cached_ptx));
    }

    let ptx = compile_uncached(name, source, major, minor, true)?;

    if let Some(ref path) = cache_path
        && let Some(ptx_bytes) = ptx.as_bytes()
        && let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_ok()
    {
        let tmp = path.with_extension(format!("ptx.tmp.{}", std::process::id()));
        let trimmed = ptx_bytes.strip_suffix(&[0]).unwrap_or(ptx_bytes);
        if std::fs::write(&tmp, trimmed).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
    Ok(ptx)
}

/// Returns the dynamically loaded NVRTC `(major, minor)` version if `libnvrtc` is present on this
/// host, or `None` when NVRTC is unavailable (e.g. macOS or Linux without CUDA Toolkit).
///
/// Requires zero physical NVIDIA GPUs and does not initialize the CUDA driver.
#[must_use]
#[allow(unsafe_code)]
pub fn nvrtc_version() -> Option<(i32, i32)> {
    // SAFETY: `is_culib_present` probes `libnvrtc` via `dlopen` without panicking; only when
    // present do we invoke `nvrtcVersion` with valid stack pointers.
    unsafe {
        if !cudarc::nvrtc::sys::is_culib_present() {
            return None;
        }
        let mut major: i32 = 0;
        let mut minor: i32 = 0;
        if cudarc::nvrtc::sys::nvrtcVersion(&raw mut major, &raw mut minor)
            == cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS
        {
            Some((major, minor))
        } else {
            None
        }
    }
}

/// Compiles `bundle` to PTX via NVRTC for compute capability `(major, minor)` without requiring a
/// GPU or reading/writing the on-disk PTX cache.
///
/// Uses the exact same NVRTC compiler flags as runtime module loading (`--std=c++17`,
/// `compute_90a` + `-DTENSA_CUDA_SM90A=1`, `compute_120a` + `-DTENSA_CUDA_SM120A=1`), without
/// masking `compute_120a` compilation errors behind a fallback. Returns the compiled PTX byte
/// count on success.
///
/// # Errors
///
/// Returns [`BackendError::Pipeline`] containing the NVRTC compiler log on compilation failure.
pub fn compile_bundle_offline(bundle: &CudaSourceBundle, major: i32, minor: i32) -> Result<usize> {
    compile_source_offline(bundle.name, &bundle.translation_unit(), major, minor)
}

/// Compiles a standalone CUDA C++ translation unit string to PTX via NVRTC for compute capability
/// `(major, minor)` without requiring a GPU or touching the on-disk PTX cache.
///
/// Returns the compiled PTX byte count on success.
///
/// # Errors
///
/// Returns [`BackendError::Pipeline`] containing the NVRTC compiler log on compilation failure.
pub fn compile_source_offline(name: &str, source: &str, major: i32, minor: i32) -> Result<usize> {
    let ptx = compile_uncached(name, source, major, minor, false)?;
    Ok(ptx.as_bytes().map_or(0, <[u8]>::len))
}

/// Compiles every kernel in `bundle` to PTX for compute capability `major.minor`.
///
/// # Errors
///
/// Returns [`BackendError::Pipeline`] with the NVRTC log when compilation fails.
pub(crate) fn compile_bundle(bundle: &CudaSourceBundle, major: i32, minor: i32) -> Result<Ptx> {
    compile_cached(bundle.name, &bundle.translation_unit(), major, minor)
}

/// Compiles a standalone runtime-generated CUDA C++ source string to PTX via NVRTC (used by
/// `tensa-graph` parameterized JIT fusion).
///
/// # Errors
///
/// Returns [`BackendError::Pipeline`] with the NVRTC log when compilation fails.
pub(crate) fn compile_source(name: &str, source: &str, major: i32, minor: i32) -> Result<Ptx> {
    compile_cached(name, source, major, minor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_produce_deterministic_ptx_cache_key_sensitive_to_arch_and_source() {
        let k1 = ptx_cache_key("vision_train", "extern \"C\" __global__ void f() {}", 9, 0);
        let k2 = ptx_cache_key("vision_train", "extern \"C\" __global__ void f() {}", 9, 0);
        let k_arch = ptx_cache_key("vision_train", "extern \"C\" __global__ void f() {}", 8, 9);
        let k_sm120 = ptx_cache_key("vision_train", "extern \"C\" __global__ void f() {}", 12, 0);
        let k_src = ptx_cache_key("vision_train", "extern \"C\" __global__ void g() {}", 9, 0);
        assert_eq!(k1, k2);
        assert_ne!(k1, k_arch);
        assert_ne!(k1, k_sm120);
        assert_ne!(k1, k_src);
        assert!(k1.starts_with("vision_train_sm90a_"));
        assert!(k_sm120.starts_with("vision_train_sm120a_"));
        assert!(k_arch.starts_with("vision_train_sm89_"));
        assert!(k1.ends_with(".ptx"));
    }
}
