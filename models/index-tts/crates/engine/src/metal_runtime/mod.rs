//! Zero-MLX native Apple Metal 2/3/4 AOT compute runtime for `index-tts-rs`, backed by the shared
//! `tensa-metal` GPU context and isolated `MetalLibrary` (`clade:RFC-109`, `clade:DES-437`).
//!
//! All raw `objc2-metal` FFI stays inside `tensa-metal`; this crate enforces
//! `#![forbid(unsafe_code)]`.
pub mod asr_ops;
pub mod audio_ops;
pub mod context;
pub mod loader;
pub mod ops;

use thiserror::Error;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/itts_metallib.rs"));

/// Embedded NVIDIA CUDA C++ source bundle for IndexTTS-2.5 model kernels (`clade:RFC-109`).
#[cfg(feature = "cuda")]
pub const ITTS_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "itts_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[
        ("dense_ops.cu", include_str!("../../cuda/dense_ops.cu")),
        (
            "attention_ops.cu",
            include_str!("../../cuda/attention_ops.cu"),
        ),
        (
            "conv_audio_ops.cu",
            include_str!("../../cuda/conv_audio_ops.cu"),
        ),
        ("asr_f16_ops.cu", include_str!("../../cuda/asr_f16_ops.cu")),
    ],
};

/// Errors produced by the native Apple Metal runtime and safetensors loader.
#[derive(Debug, Error)]
pub enum MetalError {
    /// No Metal GPU device was found on this host.
    #[error("no Apple Metal GPU device found")]
    NoDevice,
    /// Metal object creation or pipeline compilation failed.
    #[error("Metal initialization failed: {0}")]
    Init(String),
    /// Requested compute kernel function was not found in the embedded `.metallib`.
    #[error("missing Metal kernel '{0}'")]
    MissingKernel(String),
    /// GPU command buffer reported an execution error.
    #[error("Metal command buffer execution failed: {0}")]
    CommandBuffer(String),
    /// Safetensors header, key lookup, or dtype error.
    #[error("safetensors error: {0}")]
    Safetensors(String),
    /// Buffer bounds, alignment, or tensor shape mismatch.
    #[error("invalid buffer/tensor shape: {0}")]
    Shape(String),
    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<tensa_core::BackendError> for MetalError {
    fn from(err: tensa_core::BackendError) -> Self {
        match tensa_model_kit::runtime::classify_backend_error(err, true) {
            tensa_model_kit::runtime::BackendErrorClass::NoDevice => Self::NoDevice,
            tensa_model_kit::runtime::BackendErrorClass::MissingKernel(name) => {
                Self::MissingKernel(name)
            }
            tensa_model_kit::runtime::BackendErrorClass::Execution(msg) => Self::CommandBuffer(msg),
            tensa_model_kit::runtime::BackendErrorClass::Shape(msg) => Self::Shape(msg),
            tensa_model_kit::runtime::BackendErrorClass::Io(source) => Self::Io(source),
            tensa_model_kit::runtime::BackendErrorClass::Init(msg) => Self::Init(msg),
            other => Self::Init(format!("{other:?}")),
        }
    }
}

pub use asr_ops::AsrMetalOps;
pub use audio_ops::AudioMetalOps;
pub use context::{
    BufferSlice, CommandBatch, DeviceContext, MetalBuffer, MetalContext, MetalResidencySet,
    MetalTier, PodElement, ScratchArena, with_autoreleasepool,
};
pub use loader::{LinearWeightF32, QuantizedLinearF32, SafetensorsReader, TensorInfo};
pub use ops::MetalOps;

#[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn parse_metallib_os_version(bytes: &[u8]) -> (u16, u16) {
        assert!(bytes.len() >= 16, "metallib too short: {}", bytes.len());
        assert_eq!(
            bytes.get(0..4),
            Some(b"MTLB".as_slice()),
            "missing MTLB magic header"
        );
        let major = u16::from_le_bytes([
            bytes.get(12).copied().unwrap_or(0),
            bytes.get(13).copied().unwrap_or(0),
        ]);
        let minor = u16::from_le_bytes([
            bytes.get(14).copied().unwrap_or(0),
            bytes.get(15).copied().unwrap_or(0),
        ]);
        (major, minor)
    }

    #[test]
    fn test_should_stamp_portable_macos_deployment_targets_in_embedded_metallibs() {
        let m2_bytes = ITTS_METALLIB
            .metal2
            .expect("Metal 2.4 compat metallib must be embedded");
        let (m2_major, m2_minor) = parse_metallib_os_version(m2_bytes);
        assert!(
            m2_major <= 13,
            "Metal 2.4 compat metallib deployment target too high: macOS {m2_major}.{m2_minor}"
        );

        let (m3_major, m3_minor) = parse_metallib_os_version(ITTS_METALLIB.metal3);
        assert!(
            m3_major <= 15,
            "Metal 3 metallib deployment target too high: macOS {m3_major}.{m3_minor}"
        );

        if let Some(m4_bytes) = ITTS_METALLIB.metal4 {
            let (m4_major, m4_minor) = parse_metallib_os_version(m4_bytes);
            assert_eq!(
                (m4_major, m4_minor),
                (26, 0),
                "Metal 4 metallib must target macOS 26.0, got macOS {m4_major}.{m4_minor}"
            );
        }
    }

    #[test]
    fn test_should_initialize_all_embedded_metal_tiers() {
        let m2 = MetalContext::new_metal2().expect("Metal 2.4 compat tier must load");
        assert_eq!(m2.tier(), MetalTier::Metal2Compat);
        assert!(!m2.supports_nax());

        let m3 = MetalContext::new_metal3().expect("Metal 3 tier must load");
        assert_eq!(m3.tier(), MetalTier::Metal3);
        assert!(!m3.supports_nax());

        let default_ctx = MetalContext::new().expect("default Metal tier must load");
        assert!(default_ctx.aot_metallib_kb() > 0);
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_bundle_tests {
    use super::*;

    #[test]
    fn test_should_assemble_index_tts_cuda_translation_unit() {
        let tu = ITTS_CUDA_BUNDLE.translation_unit();
        assert!(!tu.is_empty());
        for kernel in [
            "groupnorm1_f32",
            "sdpa_full_d64_f32",
            "rel_key_attn_f32",
            "kaiser_upsample_2x_snake_f32",
            "f16_gemm",
            "f16_gemm_nax",
            "sensevoice_ctc_emissions_f16",
        ] {
            assert!(
                tu.contains(kernel),
                "missing kernel '{kernel}' in ITTS_CUDA_BUNDLE"
            );
        }
    }
}
