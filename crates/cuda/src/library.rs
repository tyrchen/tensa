//! Generic NVRTC compilation of [`tensa_core::CudaSourceBundle`] kernel libraries
//! (`clade:RFC-109`, `clade:DES-439`).

use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use tensa_core::{BackendError, CudaSourceBundle, Result};

/// Compiles every kernel in `bundle` to PTX for compute capability `major.minor`.
///
/// # Errors
///
/// Returns [`BackendError::Pipeline`] with the NVRTC log when compilation fails.
pub(crate) fn compile_bundle(bundle: &CudaSourceBundle, major: i32, minor: i32) -> Result<Ptx> {
    let opts = CompileOptions {
        options: vec![
            format!("--gpu-architecture=compute_{major}{minor}"),
            "--std=c++17".to_owned(),
        ],
        name: Some(bundle.name.to_owned()),
        ..CompileOptions::default()
    };
    compile_ptx_with_opts(bundle.translation_unit(), opts).map_err(|err| BackendError::Pipeline {
        name: bundle.name.to_owned(),
        reason: format!("NVRTC compilation failed: {err}"),
    })
}

/// Compiles a standalone runtime-generated CUDA C++ source string to PTX via NVRTC (used by
/// `tensa-graph` parameterized JIT fusion).
///
/// # Errors
///
/// Returns [`BackendError::Pipeline`] with the NVRTC log when compilation fails.
pub(crate) fn compile_source(name: &str, source: &str, major: i32, minor: i32) -> Result<Ptx> {
    let opts = CompileOptions {
        options: vec![
            format!("--gpu-architecture=compute_{major}{minor}"),
            "--std=c++17".to_owned(),
        ],
        name: Some(name.to_owned()),
        ..CompileOptions::default()
    };
    compile_ptx_with_opts(source, opts).map_err(|err| BackendError::Pipeline {
        name: name.to_owned(),
        reason: format!("NVRTC JIT compilation failed: {err}"),
    })
}
