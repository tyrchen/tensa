//! Zero-MLX, zero-`unsafe` native GPU runtime for `ace-music-rs`, built on `tensa-metal` (Apple
//! Metal 3/4 NAX) or `tensa-cuda` (NVIDIA CUDA NVRTC), `tensa-core`, and `tensa-ops`
//! (`clade:RFC-109`, `clade:DES-438`).
pub mod context;
pub mod decoder_ops;
pub mod dit_ops;
pub mod error;
pub mod gdn_attn;
pub mod loader;
pub mod ops;
pub mod quant_cache;

pub use context::{
    BufferSlice, CommandBatch, DeviceContext, InflightBatch, MetalBuffer, MetalContext,
    MetalResidencySet, PodElement, ScratchArena,
};
pub use error::{MetalError, MetalResult};
pub use loader::{
    CheckpointSummary, LinearWeight, QUANT_GROUP_SIZE, SafetensorsReader, TensorInfo,
    quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32,
};
pub use quant_cache::QuantCache;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/acemusic_metallib.rs"));

/// Embedded NVIDIA CUDA C++ source bundle for ACE-Music model kernels (`clade:RFC-109`).
#[cfg(feature = "cuda")]
pub const ACEMUSIC_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "acemusic_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[
        ("dense_ops.cu", include_str!("../../cuda/dense_ops.cu")),
        ("dit_ops.cu", include_str!("../../cuda/dit_ops.cu")),
        (
            "gdn_attn_ops.cu",
            include_str!("../../cuda/gdn_attn_ops.cu"),
        ),
        ("decoder_ops.cu", include_str!("../../cuda/decoder_ops.cu")),
    ],
};

#[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
mod tests {
    use super::*;

    #[test]
    fn test_should_initialize_metal_context_and_report_metallib_size() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok(), "Metal GPU must initialize on Apple Silicon");
        if let Ok(ctx) = ctx {
            assert_ne!(ctx.device_name(), "");
            assert!(ctx.aot_metallib_bytes() > 0);
            assert!(
                ctx.aot_metallib_bytes() < 1024 * 1024,
                "embedded metallib must stay under 1 MiB, got {}B",
                ctx.aot_metallib_bytes()
            );
        }

        let ctx_m3 = MetalContext::new_metal3();
        assert!(ctx_m3.is_ok());
        if let Ok(ctx_m3) = ctx_m3 {
            assert!(!ctx_m3.supports_nax());
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_bundle_tests {
    use super::*;

    #[test]
    fn test_should_assemble_ace_music_cuda_translation_unit() {
        let tu = ACEMUSIC_CUDA_BUNDLE.translation_unit();
        assert!(!tu.is_empty());
        for kernel in [
            "bf16_gemm_m3",
            "bf16_gemm_nax_32",
            "bf16_gemm_nax_64",
            "add_rmsnorm_offset_bf16",
            "qmv_int8_g32_bf16",
            "qmv_int4_g32_bf16",
            "qmm_int8_g32_bf16",
            "qmm_int4_g32_bf16",
            "qmm_int8_g32_tc_bf16",
            "qmm_int4_g32_tc_bf16",
            "gdn_recurrent_scan_f32",
            "gdn_recurrent_scan_fast_f32",
            "gdn_wy_prep_f32",
            "gdn_wy_scan_f32",
            "sdpa_gqa_gated_bf16",
            "sdpa_gqa_gated_decode_bf16",
            "sdpa_gqa_gated_fa2_bf16",
            "dit_concat4_bf16",
            "split_stereo_nhwc_f16",
            "conv2d_im2col_tc_f16",
            "conv_transpose2d_phase_f16",
            "conv_transpose2d_phase_tc_f16",
        ] {
            assert!(
                tu.contains(kernel),
                "missing kernel '{kernel}' in ACEMUSIC_CUDA_BUNDLE"
            );
        }
    }
}
