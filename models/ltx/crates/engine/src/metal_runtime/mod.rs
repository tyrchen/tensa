//! Zero-MLX, zero-`unsafe` native GPU runtime (Apple Metal 3/4 NAX & NVIDIA CUDA),
//! unified-memory residency/arena management, direct-`pread` safetensors loader
//! (`.comfy_quant` INT8-ConvRot + BF16), and LTX-2.5 compute kernels backed by `tensa-metal` /
//! `tensa-cuda`, `tensa-core`, and `tensa-ops` (`clade:RFC-109`, `clade:DES-419`).
pub mod context;
pub mod error;
pub mod loader;
pub mod ops;
pub mod vae_ops;

pub use context::{
    BufferSlice, CommandBatch, ComputePipeline, DeviceContext, InflightBatch, MetalBuffer,
    MetalContext, MetalResidencySet, PodElement, ScratchArena,
};
pub use error::MetalError;
pub use loader::{
    CheckpointSummary, ComfyQuantConfig, LinearWeight, SafetensorsReader, TensorInfo,
};
pub use ops::MetalOps;
pub use vae_ops::VaeMetalOps;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/ltx_metallib.rs"));

/// Embedded NVRTC CUDA C++ source bundle for all LTX-2.5 compute kernels.
#[cfg(feature = "cuda")]
pub const LTX_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "ltx_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[
        ("linear_ops.cu", include_str!("../../cuda/linear_ops.cu")),
        (
            "norm_elem_ops.cu",
            include_str!("../../cuda/norm_elem_ops.cu"),
        ),
        (
            "attention_ops.cu",
            include_str!("../../cuda/attention_ops.cu"),
        ),
        ("vae_ops.cu", include_str!("../../cuda/vae_ops.cu")),
    ],
};

#[cfg(all(test, feature = "cuda"))]
mod cuda_bundle_tests {
    use super::*;

    #[test]
    fn test_should_assemble_ltx_cuda_translation_unit() {
        let tu = LTX_CUDA_BUNDLE.translation_unit();
        assert!(!tu.is_empty());
        for kernel in [
            "fwht_block_bf16",
            "gelu_fwht_block_bf16",
            "int8_gemv",
            "int8_gemm_m3",
            "int8_gemm_nax_32",
            "int8_gemm_nax_64",
            "rmsnorm_adaln_bf16",
            "rmsnorm_adaln_fwht_bf16",
            "flash_sdpa_bf16_m3",
            "flash_sdpa_bf16_nax",
            "conv1d_tiled_f32",
            "conv2d_tiled_f32",
            "upsample_nearest_2x_f32",
            "reshape_stereo_mel_f32",
            "copy_f32",
            "add_scaled_f32",
            "cthw_f32_to_thwc_bf16",
        ] {
            assert!(
                tu.contains(kernel),
                "missing kernel '{kernel}' in LTX_CUDA_BUNDLE"
            );
        }
    }
}
