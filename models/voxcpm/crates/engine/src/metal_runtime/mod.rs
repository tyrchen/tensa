//! Zero-MLX native Apple Metal 2/3/4 AOT compute runtime for `voxcpm-rs`, backed by the shared
//! `tensa-metal` GPU context and isolated `MetalLibrary` (`clade:RFC-109`, `clade:DES-418`).
//!
//! All raw `objc2-metal` FFI stays inside `tensa-metal`; this crate enforces
//! `#![forbid(unsafe_code)]`.
pub mod context;
pub mod loader;
pub mod ops;
pub mod vae_ops;

use thiserror::Error;

#[cfg(target_os = "macos")]
include!(concat!(env!("OUT_DIR"), "/voxcpm_metallib.rs"));

/// Embedded NVIDIA CUDA C++ source bundle for VoxCPM2 (NVRTC-compiled at load time).
#[cfg(feature = "cuda")]
pub const VOXCPM_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "voxcpm_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[
        ("dense_ops.cu", include_str!("../../cuda/dense_ops.cu")),
        (
            "attention_ops.cu",
            include_str!("../../cuda/attention_ops.cu"),
        ),
        (
            "audio_vae_ops.cu",
            include_str!("../../cuda/audio_vae_ops.cu"),
        ),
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

pub use context::{
    BufferSlice, CommandBatch, ComputePipeline, DeviceContext, MetalBuffer, MetalContext,
    MetalResidencySet, MetalTier, PodElement, ScratchArena,
};
pub use loader::{EmbeddingWeight, LinearWeight, LoraWeights, SafetensorsReader, TensorInfo};
pub use ops::MetalOps;
pub use vae_ops::AudioVaeOps;

#[cfg(all(test, target_os = "macos"))]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn parse_metallib_os_version(bytes: &[u8]) -> (u16, u16) {
        assert!(bytes.len() >= 16, "metallib too short: {}", bytes.len());
        assert_eq!(&bytes[0..4], b"MTLB", "missing MTLB magic header");
        let major = u16::from_le_bytes([bytes[12], bytes[13]]);
        let minor = u16::from_le_bytes([bytes[14], bytes[15]]);
        (major, minor)
    }

    #[test]
    fn test_should_stamp_portable_macos_deployment_targets_in_embedded_metallibs() {
        let m2_bytes = VOXCPM_METALLIB
            .metal2
            .expect("Metal 2.4 compat metallib must be embedded");
        let (m2_major, m2_minor) = parse_metallib_os_version(m2_bytes);
        assert!(
            m2_major <= 13,
            "Metal 2.4 compat metallib deployment target too high: macOS {m2_major}.{m2_minor}"
        );

        let (m3_major, m3_minor) = parse_metallib_os_version(VOXCPM_METALLIB.metal3);
        assert!(
            m3_major <= 15,
            "Metal 3 metallib deployment target too high: macOS {m3_major}.{m3_minor}"
        );

        if let Some(m4_bytes) = VOXCPM_METALLIB.metal4 {
            let (m4_major, m4_minor) = parse_metallib_os_version(m4_bytes);
            assert_eq!(
                (m4_major, m4_minor),
                (26, 0),
                "Metal 4 metallib must target macOS 26.0, got macOS {m4_major}.{m4_minor}"
            );
        }
    }

    #[cfg(not(feature = "cuda"))]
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
mod cuda_tests {
    use super::*;

    #[test]
    fn test_should_embed_all_voxcpm_cuda_kernels() {
        let tu = VOXCPM_CUDA_BUNDLE.translation_unit();
        assert!(!tu.is_empty());
        for kernel in [
            "fsq_tanh_round_bf16",
            "masked_blend_bf16",
            "mask_rows_bf16",
            "concat_last_dim_bf16",
            "prepend_cls_token_bf16",
            "gather_seq_pos_bf16",
            "transpose_3d_12_bf16",
            "f32_euler_step",
            "cfm_cfg_euler_step",
            "assemble_dit_tokens_bf16",
            "slice_seq_tail_bf16",
            "apply_rope_bf16",
            "kv_cache_write_bf16",
            "sdpa_causal_gqa_bf16",
            "sdpa_full_bf16",
            "pad_or_concat_left_f32",
            "slice_time_f32",
            "dw_conv1d_f32",
            "conv1d_general_f32",
            "conv_transpose1d_f32",
            "snake1d_f32",
            "sr_cond_scale_bias_f32",
            "sr_cond_add_f32",
            "sr_cond_concat_f32",
            "add_f32",
            "tanh_f32",
            "noise_block_f32",
        ] {
            assert!(
                tu.contains(kernel),
                "VoxCPM2 CUDA bundle missing kernel {kernel}"
            );
        }
    }
}
