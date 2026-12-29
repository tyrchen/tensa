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

    let arch_options = if (major, minor) == (9, 0) {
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
    };
    let opts = CompileOptions {
        options: arch_options,
        name: Some(name.to_owned()),
        ..CompileOptions::default()
    };
    let ptx = match compile_ptx_with_opts(source, opts) {
        Ok(ptx) => ptx,
        Err(first_err) if (major, minor) == (12, 0) => {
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
            })?
        }
        Err(err) => {
            return Err(BackendError::Pipeline {
                name: name.to_owned(),
                reason: format!("NVRTC compilation failed: {err}"),
            });
        }
    };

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
