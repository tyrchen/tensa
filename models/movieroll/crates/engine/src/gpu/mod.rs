//! Backend-neutral Metal / CUDA GPU runtime for `tensa-movieroll` (`clade:RFC-170`,
//! `clade:DES-578`).
//!
//! Binds `tensa-ops` `SharedBf16Ops` (Metal 4 / MPS / cuBLASLt Tensor Cores) together with
//! MovieRoll's custom AOT Metal shaders / NVRTC CUDA kernels onto a shared [`ActiveBackend`].
#![forbid(unsafe_code)]

pub mod linear;
pub mod ops;

use std::sync::{Arc, Mutex, atomic::AtomicUsize};

use half::bf16;
pub use linear::{GpuLinear, GpuWeightStorage};
#[cfg(feature = "cuda")]
use tensa_core::CudaSourceBundle;
use tensa_core::{Backend, PodElement};
#[cfg(feature = "cuda")]
pub use tensa_cuda::{
    BufferSlice, CudaContext as ActiveBackend, CudaKernel as ActiveKernel,
    ModelCudaRuntime as ActiveRuntime, ScopedBatch, SharedBuffer,
};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub use tensa_metal::{
    BufferSlice, ComputePipeline as ActiveKernel, MetalContext as ActiveBackend,
    ModelMetalRuntime as ActiveRuntime, ScopedBatch, SharedBuffer,
};
use tensa_ops::SharedBf16Ops;

use crate::core::error::{MovieRollError, Result};

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/movieroll_kernels_metallib.rs"));

/// Embedded CUDA source bundle for MovieRoll custom kernels.
#[cfg(feature = "cuda")]
pub const MOVIEROLL_KERNELS_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
    name: "movieroll_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[(
        "movieroll_kernels.cu",
        include_str!("../../cuda/movieroll_kernels.cu"),
    )],
};

/// Shared Metal / CUDA runtime holding compiled `tensa-ops` + MovieRoll custom kernels.
pub struct MovieRollGpu {
    rt: ActiveRuntime,
    ops: SharedBf16Ops,
    dummy_buf: SharedBuffer,
    adaln_modulate_bf16: ActiveKernel,
    gate_residual_bf16: ActiveKernel,
    gate_residual_vec8_bf16: ActiveKernel,
    rmsnorm_head_bf16: ActiveKernel,
    pub(crate) split_qkv_qk_norm_bf16: ActiveKernel,
    rope_3d_bf16: ActiveKernel,
    gelu_tanh_bf16: ActiveKernel,
    gelu_tanh_vec8_bf16: ActiveKernel,
    dequant_i8_rowwise_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) dequant_i8_rowwise_vec4_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) quantize_rowwise_i8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) dequant_i32_to_bf16_epilogue: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) dequant_i32_to_bf16_vec4_epilogue: ActiveKernel,
    sdpa_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sdpa_fa2_d128_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sdpa_fa2_d64_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) sdpa_fa2_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) sdpa_fa2_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) sdpa_sparge_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) gemm_nn_bf16_nax: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) vae_conv3d_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) sparge_pool_bf16: ActiveKernel,
    rope_1d_qwen_bf16: ActiveKernel,
    causal_gqa_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    causal_gqa_fa2_d128_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    causal_gqa_fa2_d64_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) causal_gqa_fa2_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) causal_gqa_fa2_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) qmv_i8_rowwise_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) qmm_i8_rowwise_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) qmm_i8_rowwise_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) qmm_i8_rowwise_nax_bm64_bf16: Option<ActiveKernel>,
    vae_rmsnorm_bf16: ActiveKernel,
    vae_rmsnorm_warp_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) vae_conv3d_tc_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) vae_conv3d_tc_fp8: ActiveKernel,
    pub(crate) vae_conv3d_out3_rgb24_u8: ActiveKernel,
    vae_im2col_causal_3d_bf16: ActiveKernel,
    vae_im2col_causal_3d_vec8_bf16: ActiveKernel,
    pub(crate) row_softmax_scale_bf16: ActiveKernel,
    pub(crate) layernorm_affine_bf16: ActiveKernel,
    pub(crate) add_row_bias_bf16: ActiveKernel,
    pub(crate) sdpa_bias_bf16: ActiveKernel,
    pub(crate) geglu_bf16: ActiveKernel,
    pub(crate) add_bf16: ActiveKernel,
    pub(crate) add_vec8_bf16: ActiveKernel,
    pub(crate) copy_bf16: ActiveKernel,
    pub(crate) copy_vec8_bf16: ActiveKernel,
    pub(crate) vae_repeat_add_bf16: ActiveKernel,
    pub(crate) vae_upsample_dcae_bf16: ActiveKernel,
    pub(crate) vae_upsample_dcae_vec8_bf16: ActiveKernel,
    pub(crate) vae_downsample_2d_shortcut_bf16: ActiveKernel,
    pub(crate) vae_causal_attn_bf16: ActiveKernel,
    pub(crate) bf16_to_rgb24_u8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) adaln_modulate_quantize_i8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) gelu_tanh_quantize_i8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) dequant_i32_gelu_quantize_i8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) dequant_i32_gate_residual_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) qkv_i32_split_qknorm_rope_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) sage_k_mean_part_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) sage_quant_pool_q_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) sage_quant_pool_k_bf16: ActiveKernel,
    pub(crate) sparge_select_kblocks: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) sdpa_sage_i8_d128_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) sage_v_absmax_part_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) sage_quant_pack_v_fp8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) sdpa_sage2_fp8_d128_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) dequant_fp8_rowwise_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) quantize_rowwise_fp8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) adaln_modulate_quantize_fp8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) dequant_bf16_to_bf16_vec4_epilogue: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) dequant_bf16_gelu_quantize_fp8: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) dequant_bf16_gate_residual_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    pub(crate) qkv_bf16_split_qknorm_rope_bf16: ActiveKernel,
    /// Constant `[1.0_f32]` device scalar used as unity per-tensor scale for cuBLASLt FP8 GEMMs
    /// (rowwise scaling is applied in our fused BF16 epilogues).
    #[cfg(feature = "cuda")]
    pub(crate) one_f32: SharedBuffer,
    /// Reusable double-buffered BF16 scratch for streaming rowwise INT8 -> BF16 dequantization
    /// (ping-ponged to avoid Metal command-encoder WAR hazard stalls across consecutive GEMMs).
    pub(crate) dequant_scratch: Mutex<[Option<SharedBuffer>; 2]>,
    pub(crate) dequant_slot: AtomicUsize,
    /// Reusable CUDA INT8 W8A8 dynamic activation + i32 accumulator scratch buffers.
    #[cfg(feature = "cuda")]
    pub(crate) int8_w8a8_scratch: Mutex<Option<Int8W8A8Scratch>>,
    /// Reusable CUDA Smooth-K SageAttention + SpargeAttn block-sparse scratch buffers.
    #[cfg(feature = "cuda")]
    pub(crate) sage_sparge_scratch: Mutex<Option<SageSpargeScratch>>,
    /// Reusable Metal SpargeAttn block-pooling and K-block selection scratch buffers.
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub(crate) metal_sparge_scratch: Mutex<Option<MetalSpargeScratch>>,
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub(crate) struct MetalSpargeScratch {
    pub(crate) q_mean: SharedBuffer,
    pub(crate) k_mean: SharedBuffer,
    pub(crate) active_k_blocks: SharedBuffer,
    pub(crate) active_k_counts: SharedBuffer,
}

#[cfg(feature = "cuda")]
pub(crate) struct Int8W8A8Scratch {
    pub(crate) x_i8: SharedBuffer,
    pub(crate) x_scales: SharedBuffer,
    pub(crate) x_scales_alt: SharedBuffer,
    pub(crate) acc_i32: SharedBuffer,
}

#[cfg(feature = "cuda")]
pub(crate) struct SageSpargeScratch {
    pub(crate) k_mean_part: SharedBuffer,
    pub(crate) q_i8: SharedBuffer,
    pub(crate) q_scales: SharedBuffer,
    pub(crate) q_mean: SharedBuffer,
    pub(crate) k_i8: SharedBuffer,
    pub(crate) k_scales: SharedBuffer,
    pub(crate) k_mean: SharedBuffer,
    pub(crate) active_k_blocks: SharedBuffer,
    pub(crate) active_k_counts: SharedBuffer,
    pub(crate) v_fp8_t: SharedBuffer,
    pub(crate) v_scales: SharedBuffer,
}

impl std::fmt::Debug for MovieRollGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MovieRollGpu")
            .field("device", &self.device_name())
            .finish_non_exhaustive()
    }
}

impl MovieRollGpu {
    /// Binds MovieRoll compute pipelines onto a shared [`ActiveBackend`] (Metal on macOS, CUDA on
    /// Linux).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] if shader/NVRTC compilation or allocation fails.
    pub fn from_shared(shared: Arc<ActiveBackend>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let rt = ActiveRuntime::from_shared(shared, &MOVIEROLL_KERNELS_CUDA_BUNDLE)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ActiveRuntime::from_shared(shared, &MOVIEROLL_KERNELS_METALLIB, "mr_sdpa_bf16")?;

        let ops = SharedBf16Ops::for_runtime(&rt)?;
        let dummy_buf = rt.alloc_device_buffer(64)?;

        let adaln_modulate_bf16 = rt.pipeline("mr_adaln_modulate_bf16")?;
        let gate_residual_bf16 = rt.pipeline("mr_gate_residual_bf16")?;
        let gate_residual_vec8_bf16 = rt.pipeline("mr_gate_residual_vec8_bf16")?;
        let rmsnorm_head_bf16 = rt.pipeline("mr_rmsnorm_head_bf16")?;
        let split_qkv_qk_norm_bf16 = rt.pipeline("mr_split_qkv_qk_norm_bf16")?;
        let rope_3d_bf16 = rt.pipeline("mr_rope_3d_bf16")?;
        let gelu_tanh_bf16 = rt.pipeline("mr_gelu_tanh_bf16")?;
        let gelu_tanh_vec8_bf16 = rt.pipeline("mr_gelu_tanh_vec8_bf16")?;
        let dequant_i8_rowwise_bf16 = rt.pipeline("mr_dequant_i8_rowwise_bf16")?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let dequant_i8_rowwise_vec4_bf16 = rt.pipeline("mr_dequant_i8_rowwise_vec4_bf16")?;
        #[cfg(feature = "cuda")]
        let quantize_rowwise_i8 = rt.pipeline("mr_quantize_rowwise_i8")?;
        #[cfg(feature = "cuda")]
        let dequant_i32_to_bf16_epilogue = rt.pipeline("mr_dequant_i32_to_bf16_epilogue")?;
        #[cfg(feature = "cuda")]
        let dequant_i32_to_bf16_vec4_epilogue =
            rt.pipeline("mr_dequant_i32_to_bf16_vec4_epilogue")?;
        let sdpa_bf16 = rt.pipeline("mr_sdpa_bf16")?;
        #[cfg(feature = "cuda")]
        let sdpa_fa2_d128_bf16 = rt.pipeline("mr_sdpa_fa2_d128_bf16")?;
        #[cfg(feature = "cuda")]
        let sdpa_fa2_d64_bf16 = rt.pipeline("mr_sdpa_fa2_d64_bf16")?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let sdpa_fa2_bf16 = rt.pipeline("mr_sdpa_fa2_bf16")?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let sparge_pool_bf16 = rt.pipeline("mr_sparge_pool_bf16")?;
        let rope_1d_qwen_bf16 = rt.pipeline("mr_rope_1d_qwen_bf16")?;
        let causal_gqa_bf16 = rt.pipeline("mr_causal_gqa_bf16")?;
        #[cfg(feature = "cuda")]
        let causal_gqa_fa2_d128_bf16 = rt.pipeline("mr_causal_gqa_fa2_d128_bf16")?;
        #[cfg(feature = "cuda")]
        let causal_gqa_fa2_d64_bf16 = rt.pipeline("mr_causal_gqa_fa2_d64_bf16")?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let causal_gqa_fa2_bf16 = rt.pipeline("mr_causal_gqa_fa2_bf16")?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let qmv_i8_rowwise_bf16 = rt.pipeline("mr_qmv_i8_rowwise_bf16")?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let qmm_i8_rowwise_bf16 = rt.pipeline("mr_qmm_i8_rowwise_bf16")?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let (
            sdpa_fa2_nax_bf16,
            sdpa_sparge_nax_bf16,
            gemm_nn_bf16_nax,
            vae_conv3d_nax_bf16,
            causal_gqa_fa2_nax_bf16,
            qmm_i8_rowwise_nax_bf16,
            qmm_i8_rowwise_nax_bm64_bf16,
        ) = if ops.supports_nax() {
            (
                Some(rt.pipeline("mr_sdpa_fa2_nax_bf16")?),
                Some(rt.pipeline("mr_sdpa_sparge_nax_bf16")?),
                Some(rt.pipeline("mr_gemm_nn_bf16_nax")?),
                Some(rt.pipeline("mr_vae_conv3d_nax_bf16")?),
                Some(rt.pipeline("mr_causal_gqa_fa2_nax_bf16")?),
                Some(rt.pipeline("mr_qmm_i8_rowwise_nax_bf16")?),
                Some(rt.pipeline("mr_qmm_i8_rowwise_nax_bm64_bf16")?),
            )
        } else {
            (None, None, None, None, None, None, None)
        };
        let vae_rmsnorm_bf16 = rt.pipeline("mr_vae_rmsnorm_bf16")?;
        let vae_rmsnorm_warp_bf16 = rt.pipeline("mr_vae_rmsnorm_warp_bf16")?;
        #[cfg(feature = "cuda")]
        let vae_conv3d_tc_bf16 = rt.pipeline("mr_vae_conv3d_tc_bf16")?;
        #[cfg(feature = "cuda")]
        let vae_conv3d_tc_fp8 = rt.pipeline("mr_vae_conv3d_tc_fp8")?;
        let vae_conv3d_out3_rgb24_u8 = rt.pipeline("mr_vae_conv3d_out3_rgb24_u8")?;
        let vae_im2col_causal_3d_bf16 = rt.pipeline("mr_vae_im2col_causal_3d_bf16")?;
        let vae_im2col_causal_3d_vec8_bf16 = rt.pipeline("mr_vae_im2col_causal_3d_vec8_bf16")?;
        let row_softmax_scale_bf16 = rt.pipeline("mr_row_softmax_scale_bf16")?;
        let layernorm_affine_bf16 = rt.pipeline("mr_layernorm_affine_bf16")?;
        let add_row_bias_bf16 = rt.pipeline("mr_add_row_bias_bf16")?;
        let sdpa_bias_bf16 = rt.pipeline("mr_sdpa_bias_bf16")?;
        let geglu_bf16 = rt.pipeline("mr_geglu_bf16")?;
        let add_bf16 = rt.pipeline("mr_add_bf16")?;
        let add_vec8_bf16 = rt.pipeline("mr_add_vec8_bf16")?;
        let copy_bf16 = rt.pipeline("mr_copy_bf16")?;
        let copy_vec8_bf16 = rt.pipeline("mr_copy_vec8_bf16")?;
        let vae_repeat_add_bf16 = rt.pipeline("mr_vae_repeat_add_bf16")?;
        let vae_upsample_dcae_bf16 = rt.pipeline("mr_vae_upsample_dcae_bf16")?;
        let vae_upsample_dcae_vec8_bf16 = rt.pipeline("mr_vae_upsample_dcae_vec8_bf16")?;
        let vae_downsample_2d_shortcut_bf16 = rt.pipeline("mr_vae_downsample_2d_shortcut_bf16")?;
        let vae_causal_attn_bf16 = rt.pipeline("mr_vae_causal_attn_bf16")?;
        let bf16_to_rgb24_u8 = rt.pipeline("mr_bf16_to_rgb24_u8")?;
        #[cfg(feature = "cuda")]
        let adaln_modulate_quantize_i8 = rt.pipeline("mr_adaln_modulate_quantize_i8")?;
        #[cfg(feature = "cuda")]
        let gelu_tanh_quantize_i8 = rt.pipeline("mr_gelu_tanh_quantize_i8")?;
        #[cfg(feature = "cuda")]
        let dequant_i32_gelu_quantize_i8 = rt.pipeline("mr_dequant_i32_gelu_quantize_i8")?;
        #[cfg(feature = "cuda")]
        let dequant_i32_gate_residual_bf16 = rt.pipeline("mr_dequant_i32_gate_residual_bf16")?;
        #[cfg(feature = "cuda")]
        let qkv_i32_split_qknorm_rope_bf16 = rt.pipeline("mr_qkv_i32_split_qknorm_rope_bf16")?;
        #[cfg(feature = "cuda")]
        let sage_k_mean_part_bf16 = rt.pipeline("mr_sage_k_mean_part_bf16")?;
        #[cfg(feature = "cuda")]
        let sage_quant_pool_q_bf16 = rt.pipeline("mr_sage_quant_pool_q_bf16")?;
        #[cfg(feature = "cuda")]
        let sage_quant_pool_k_bf16 = rt.pipeline("mr_sage_quant_pool_k_bf16")?;
        let sparge_select_kblocks = rt.pipeline("mr_sparge_select_kblocks")?;
        #[cfg(feature = "cuda")]
        let sdpa_sage_i8_d128_bf16 = rt.pipeline("mr_sdpa_sage_i8_d128_bf16")?;
        #[cfg(feature = "cuda")]
        let sage_v_absmax_part_bf16 = rt.pipeline("mr_sage_v_absmax_part_bf16")?;
        #[cfg(feature = "cuda")]
        let sage_quant_pack_v_fp8 = rt.pipeline("mr_sage_quant_pack_v_fp8")?;
        #[cfg(feature = "cuda")]
        let sdpa_sage2_fp8_d128_bf16 = rt.pipeline("mr_sdpa_sage2_fp8_d128_bf16")?;
        #[cfg(feature = "cuda")]
        let dequant_fp8_rowwise_bf16 = rt.pipeline("mr_dequant_fp8_rowwise_bf16")?;
        #[cfg(feature = "cuda")]
        let quantize_rowwise_fp8 = rt.pipeline("mr_quantize_rowwise_fp8")?;
        #[cfg(feature = "cuda")]
        let adaln_modulate_quantize_fp8 = rt.pipeline("mr_adaln_modulate_quantize_fp8")?;
        #[cfg(feature = "cuda")]
        let dequant_bf16_to_bf16_vec4_epilogue =
            rt.pipeline("mr_dequant_bf16_to_bf16_vec4_epilogue")?;
        #[cfg(feature = "cuda")]
        let dequant_bf16_gelu_quantize_fp8 = rt.pipeline("mr_dequant_bf16_gelu_quantize_fp8")?;
        #[cfg(feature = "cuda")]
        let dequant_bf16_gate_residual_bf16 = rt.pipeline("mr_dequant_bf16_gate_residual_bf16")?;
        #[cfg(feature = "cuda")]
        let qkv_bf16_split_qknorm_rope_bf16 = rt.pipeline("mr_qkv_bf16_split_qknorm_rope_bf16")?;
        #[cfg(feature = "cuda")]
        let one_f32 = rt.device_buffer_from_slice(&[1.0_f32; 4])?;

        Ok(Self {
            rt,
            ops,
            dummy_buf,
            adaln_modulate_bf16,
            gate_residual_bf16,
            gate_residual_vec8_bf16,
            rmsnorm_head_bf16,
            split_qkv_qk_norm_bf16,
            rope_3d_bf16,
            gelu_tanh_bf16,
            gelu_tanh_vec8_bf16,
            dequant_i8_rowwise_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            dequant_i8_rowwise_vec4_bf16,
            #[cfg(feature = "cuda")]
            quantize_rowwise_i8,
            #[cfg(feature = "cuda")]
            dequant_i32_to_bf16_epilogue,
            #[cfg(feature = "cuda")]
            dequant_i32_to_bf16_vec4_epilogue,
            sdpa_bf16,
            #[cfg(feature = "cuda")]
            sdpa_fa2_d128_bf16,
            #[cfg(feature = "cuda")]
            sdpa_fa2_d64_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            sdpa_fa2_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            sdpa_fa2_nax_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            sdpa_sparge_nax_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            gemm_nn_bf16_nax,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            vae_conv3d_nax_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            sparge_pool_bf16,
            rope_1d_qwen_bf16,
            causal_gqa_bf16,
            #[cfg(feature = "cuda")]
            causal_gqa_fa2_d128_bf16,
            #[cfg(feature = "cuda")]
            causal_gqa_fa2_d64_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            causal_gqa_fa2_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            causal_gqa_fa2_nax_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            qmv_i8_rowwise_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            qmm_i8_rowwise_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            qmm_i8_rowwise_nax_bf16,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            qmm_i8_rowwise_nax_bm64_bf16,
            vae_rmsnorm_bf16,
            vae_rmsnorm_warp_bf16,
            #[cfg(feature = "cuda")]
            vae_conv3d_tc_bf16,
            #[cfg(feature = "cuda")]
            vae_conv3d_tc_fp8,
            vae_conv3d_out3_rgb24_u8,
            vae_im2col_causal_3d_bf16,
            vae_im2col_causal_3d_vec8_bf16,
            row_softmax_scale_bf16,
            layernorm_affine_bf16,
            add_row_bias_bf16,
            sdpa_bias_bf16,
            geglu_bf16,
            add_bf16,
            add_vec8_bf16,
            copy_bf16,
            copy_vec8_bf16,
            vae_repeat_add_bf16,
            vae_upsample_dcae_bf16,
            vae_upsample_dcae_vec8_bf16,
            vae_downsample_2d_shortcut_bf16,
            vae_causal_attn_bf16,
            bf16_to_rgb24_u8,
            #[cfg(feature = "cuda")]
            adaln_modulate_quantize_i8,
            #[cfg(feature = "cuda")]
            gelu_tanh_quantize_i8,
            #[cfg(feature = "cuda")]
            dequant_i32_gelu_quantize_i8,
            #[cfg(feature = "cuda")]
            dequant_i32_gate_residual_bf16,
            #[cfg(feature = "cuda")]
            qkv_i32_split_qknorm_rope_bf16,
            #[cfg(feature = "cuda")]
            sage_k_mean_part_bf16,
            #[cfg(feature = "cuda")]
            sage_quant_pool_q_bf16,
            #[cfg(feature = "cuda")]
            sage_quant_pool_k_bf16,
            sparge_select_kblocks,
            #[cfg(feature = "cuda")]
            sdpa_sage_i8_d128_bf16,
            #[cfg(feature = "cuda")]
            sage_v_absmax_part_bf16,
            #[cfg(feature = "cuda")]
            sage_quant_pack_v_fp8,
            #[cfg(feature = "cuda")]
            sdpa_sage2_fp8_d128_bf16,
            #[cfg(feature = "cuda")]
            dequant_fp8_rowwise_bf16,
            #[cfg(feature = "cuda")]
            quantize_rowwise_fp8,
            #[cfg(feature = "cuda")]
            adaln_modulate_quantize_fp8,
            #[cfg(feature = "cuda")]
            dequant_bf16_to_bf16_vec4_epilogue,
            #[cfg(feature = "cuda")]
            dequant_bf16_gelu_quantize_fp8,
            #[cfg(feature = "cuda")]
            dequant_bf16_gate_residual_bf16,
            #[cfg(feature = "cuda")]
            qkv_bf16_split_qknorm_rope_bf16,
            #[cfg(feature = "cuda")]
            one_f32,
            dequant_scratch: Mutex::new([None, None]),
            dequant_slot: AtomicUsize::new(0),
            #[cfg(feature = "cuda")]
            int8_w8a8_scratch: Mutex::new(None),
            #[cfg(feature = "cuda")]
            sage_sparge_scratch: Mutex::new(None),
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            metal_sparge_scratch: Mutex::new(None),
        })
    }

    /// Returns the shared underlying Metal or CUDA backend context.
    #[must_use]
    pub fn shared_backend(&self) -> Arc<ActiveBackend> {
        self.rt.shared_context()
    }

    /// Borrows the shared `tensa-ops` BF16 Tensor Core / MPS operator library.
    #[must_use]
    pub const fn ops(&self) -> &SharedBf16Ops {
        &self.ops
    }

    /// Human-readable device name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.rt.shared_context().device_name().to_owned()
    }

    /// Returns `true` when Apple Silicon Metal 4 NAX tensor-op kernels are active.
    #[must_use]
    pub const fn supports_metal4_nax(&self) -> bool {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            self.ops.supports_nax()
        }
        #[cfg(feature = "cuda")]
        {
            false
        }
    }

    /// Live device memory allocated by this process in bytes.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.rt.shared_context().current_allocated_bytes()
    }

    /// Releases reusable temporary scratch buffers to reclaim VRAM.
    pub fn clear_scratch(&self) {
        if let Ok(mut guard) = self.dequant_scratch.lock() {
            *guard = [None, None];
        }
        #[cfg(feature = "cuda")]
        if let Ok(mut guard) = self.int8_w8a8_scratch.lock() {
            *guard = None;
        }
        #[cfg(feature = "cuda")]
        if let Ok(mut guard) = self.sage_sparge_scratch.lock() {
            *guard = None;
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if let Ok(mut guard) = self.metal_sparge_scratch.lock() {
            *guard = None;
        }
    }

    /// Allocates an uninitialized device buffer of `bytes` bytes (minimum 16 bytes).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on allocation failure.
    pub fn alloc_buffer(&self, bytes: usize) -> Result<SharedBuffer> {
        Ok(self.rt.alloc_device_buffer(bytes.max(16))?)
    }

    /// Allocates a zeroed device buffer of `bytes` bytes (`Placement::Device`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on allocation failure.
    pub fn alloc_zeroed_buffer(&self, bytes: usize) -> Result<SharedBuffer> {
        Ok(self.rt.alloc_zeroed_device_buffer(bytes.max(16))?)
    }

    /// Uploads a typed POD slice to a newly allocated device-resident GPU buffer.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on upload failure.
    pub fn buffer_from_slice<T: PodElement>(&self, data: &[T]) -> Result<SharedBuffer> {
        if data.is_empty() {
            return self.alloc_zeroed_buffer(16);
        }
        Ok(self.rt.device_buffer_from_slice(data)?)
    }

    /// Converts an `f32` slice to `bf16` and uploads it to a GPU buffer.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on upload failure.
    pub fn buffer_from_f32_as_bf16(&self, data: &[f32]) -> Result<SharedBuffer> {
        let raw: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        self.buffer_from_slice(&raw)
    }

    /// Reads `count` BF16 elements from `buf` starting at `byte_offset` back to host `Vec<f32>`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on device readback failure.
    pub fn read_bf16_as_f32_at(
        &self,
        buf: &SharedBuffer,
        byte_offset: usize,
        count: usize,
    ) -> Result<Vec<f32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = count.checked_mul(2).ok_or_else(|| {
            MovieRollError::Invariant("read_bf16_as_f32_at size overflow".to_owned())
        })?;
        let mut raw = vec![0u8; bytes];
        self.rt.read_device_bytes_at(buf, byte_offset, &mut raw)?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect())
    }

    /// Reads `count` raw bytes from `buf` starting at offset 0 back to host `Vec<u8>`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on device readback failure.
    pub fn read_u8(&self, buf: &SharedBuffer, count: usize) -> Result<Vec<u8>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; count];
        self.rt.read_device_bytes_at(buf, 0, &mut raw)?;
        Ok(raw)
    }

    /// Reads `count` BF16 elements from `buf` back to host `Vec<f32>`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on device readback failure.
    pub fn read_bf16_as_f32(&self, buf: &SharedBuffer, count: usize) -> Result<Vec<f32>> {
        self.read_bf16_as_f32_at(buf, 0, count)
    }

    /// Opens a command batch on the active GPU stream/queue.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on batch creation failure.
    pub fn begin_batch(&self) -> Result<ScopedBatch> {
        Ok(self.rt.begin_batch()?)
    }

    /// Synchronizes pending GPU commands on the shared backend.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on sync error.
    pub fn sync(&self) -> Result<()> {
        let batch = self.begin_batch()?;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Executes `Y[M, N] = X[M, K] @ W[N, K]^T + bias` in BF16 via `SharedBf16Ops` Tensor Cores.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Backend`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        w: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        self.ops.linear_bf16(batch, x, w, bias, y, m, k, n, true)?;
        Ok(())
    }

    /// Dispatches `mr_adaln_modulate_bf16` over `[rows, dim]` with contiguous `[frames, dim]`
    /// modulation tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
        eps: f32,
    ) -> Result<()> {
        self.adaln_modulate_strided_bf16(batch, x, shift, scale, out, rows, dim, tpf, eps, dim)
    }

    /// Dispatches `mr_adaln_modulate_bf16` over `[rows, dim]` reading per-frame `shift`/`scale`
    /// with row stride `mod_stride` (e.g. `6 * dim` for fused `Mod6`).
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_strided_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(dim)
            .map_err(|_| MovieRollError::Invariant("dim overflows u32".to_owned()))?;
        let tpf_u = u32::try_from(tpf.max(1))
            .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;
        let ms_u = u32::try_from(mod_stride.max(dim))
            .map_err(|_| MovieRollError::Invariant("mod_stride overflows u32".to_owned()))?;
        batch.set_pipeline(&self.adaln_modulate_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, shift);
        batch.set_slice(2, scale);
        batch.set_slice(3, out);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &tpf_u);
        batch.set_bytes(6, &eps);
        batch.set_bytes(7, &ms_u);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches `mr_gate_residual_bf16`: `out = res + upd * gate[row / tpf]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_residual_bf16(
        &self,
        batch: &ScopedBatch,
        res: BufferSlice<'_>,
        upd: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
    ) -> Result<()> {
        self.gate_residual_strided_bf16(batch, res, upd, gate, out, rows, dim, tpf, dim)
    }

    /// Dispatches gated residual addition with per-frame `gate` row stride `mod_stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_residual_strided_bf16(
        &self,
        batch: &ScopedBatch,
        res: BufferSlice<'_>,
        upd: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
        mod_stride: usize,
    ) -> Result<()> {
        let total = rows * dim;
        if total == 0 {
            return Ok(());
        }
        if dim.is_multiple_of(8)
            && mod_stride.is_multiple_of(8)
            && res.offset().is_multiple_of(16)
            && upd.offset().is_multiple_of(16)
            && gate.offset().is_multiple_of(16)
            && out.offset().is_multiple_of(16)
        {
            let rows_u = u32::try_from(rows)
                .map_err(|_| MovieRollError::Invariant("rows overflows u32".to_owned()))?;
            let dim8_u = u32::try_from(dim / 8)
                .map_err(|_| MovieRollError::Invariant("dim8 overflows u32".to_owned()))?;
            let tpf_u = u32::try_from(tpf.max(1))
                .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;
            let ms8_u = u32::try_from(mod_stride / 8)
                .map_err(|_| MovieRollError::Invariant("mod_stride8 overflows u32".to_owned()))?;
            batch.set_pipeline(&self.gate_residual_vec8_bf16);
            batch.set_slice(0, res);
            batch.set_slice(1, upd);
            batch.set_slice(2, gate);
            batch.set_slice(3, out);
            batch.set_bytes(4, &rows_u);
            batch.set_bytes(5, &dim8_u);
            batch.set_bytes(6, &tpf_u);
            batch.set_bytes(7, &ms8_u);
            batch.dispatch_threadgroups(((dim / 8).div_ceil(256), rows, 1), (256, 1, 1));
            return Ok(());
        }
        let total_u = u32::try_from(total)
            .map_err(|_| MovieRollError::Invariant("total overflows u32".to_owned()))?;
        let dim_u = u32::try_from(dim)
            .map_err(|_| MovieRollError::Invariant("dim overflows u32".to_owned()))?;
        let tpf_u = u32::try_from(tpf.max(1))
            .map_err(|_| MovieRollError::Invariant("tpf overflows u32".to_owned()))?;
        let ms_u = u32::try_from(mod_stride.max(dim))
            .map_err(|_| MovieRollError::Invariant("mod_stride overflows u32".to_owned()))?;
        batch.set_pipeline(&self.gate_residual_bf16);
        batch.set_slice(0, res);
        batch.set_slice(1, upd);
        batch.set_slice(2, gate);
        batch.set_slice(3, out);
        batch.set_bytes(4, &total_u);
        batch.set_bytes(5, &dim_u);
        batch.set_bytes(6, &tpf_u);
        batch.set_bytes(7, &ms_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches per-head QK-RMSNorm `mr_rmsnorm_head_bf16` over `[rows, head_dim]` (1 warp/head).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_head_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || head_dim == 0 {
            return Ok(());
        }
        let rows_u = u32::try_from(rows)
            .map_err(|_| MovieRollError::Invariant("rows overflows u32".to_owned()))?;
        let hd_u = u32::try_from(head_dim)
            .map_err(|_| MovieRollError::Invariant("head_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.rmsnorm_head_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, weight);
        batch.set_slice(2, out);
        batch.set_bytes(3, &rows_u);
        batch.set_bytes(4, &hd_u);
        batch.set_bytes(5, &eps);
        batch.dispatch_threadgroups((rows.div_ceil(4), 1, 1), (128, 1, 1));
        Ok(())
    }

    /// Dispatches 3D interleaved axial RoPE `mr_rope_3d_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_3d_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cos_f32: BufferSlice<'_>,
        sin_f32: BufferSlice<'_>,
        out: BufferSlice<'_>,
        num_tokens: usize,
        heads_num: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = num_tokens * heads_num * (head_dim / 2);
        if total == 0 {
            return Ok(());
        }
        let t_u = u32::try_from(num_tokens)
            .map_err(|_| MovieRollError::Invariant("num_tokens overflows u32".to_owned()))?;
        let h_u = u32::try_from(heads_num)
            .map_err(|_| MovieRollError::Invariant("heads_num overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| MovieRollError::Invariant("head_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.rope_3d_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, cos_f32);
        batch.set_slice(2, sin_f32);
        batch.set_slice(3, out);
        batch.set_bytes(4, &t_u);
        batch.set_bytes(5, &h_u);
        batch.set_bytes(6, &d_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches `mr_gelu_tanh_bf16` (or 128-bit `mr_gelu_tanh_vec8_bf16` on CUDA) over `total`
    /// BF16 elements.
    pub fn gelu_tanh_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        if total.is_multiple_of(8)
            && x.offset().is_multiple_of(16)
            && out.offset().is_multiple_of(16)
        {
            let total8 = total / 8;
            let total8_u = u32::try_from(total8)
                .map_err(|_| MovieRollError::Invariant("total8 overflows u32".to_owned()))?;
            batch.set_pipeline(&self.gelu_tanh_vec8_bf16);
            batch.set_slice(0, x);
            batch.set_slice(1, out);
            batch.set_bytes(2, &total8_u);
            batch.dispatch_threadgroups((total8.div_ceil(256), 1, 1), (256, 1, 1));
            return Ok(());
        }
        let total_u = u32::try_from(total)
            .map_err(|_| MovieRollError::Invariant("total overflows u32".to_owned()))?;
        batch.set_pipeline(&self.gelu_tanh_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &total_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dequantizes rowwise INT8 weight `[rows, cols]` + `scales [rows]` into BF16 `out`.
    pub fn dequant_i8_rowwise_bf16(
        &self,
        batch: &ScopedBatch,
        w_i8: BufferSlice<'_>,
        scales_f32: BufferSlice<'_>,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let total = rows * cols;
        if total == 0 {
            return Ok(());
        }
        let r_u = u32::try_from(rows)
            .map_err(|_| MovieRollError::Invariant("rows overflows u32".to_owned()))?;
        let c_u = u32::try_from(cols)
            .map_err(|_| MovieRollError::Invariant("cols overflows u32".to_owned()))?;
        batch.set_pipeline(&self.dequant_i8_rowwise_bf16);
        batch.set_slice(0, w_i8);
        batch.set_slice(1, scales_f32);
        batch.set_slice(2, out_bf16);
        batch.set_bytes(3, &r_u);
        batch.set_bytes(4, &c_u);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches online-softmax multi-head SDPA `mr_sdpa_bf16` over NHD BF16 buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        q_len: usize,
        k_len: usize,
        heads_num: usize,
        head_dim: usize,
    ) -> Result<()> {
        if q_len == 0 || k_len == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 128 {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_sdpa_bf16 requires head_dim in 1..=128, got {head_dim}"
            )));
        }
        let ql = u32::try_from(q_len)
            .map_err(|_| MovieRollError::Invariant("q_len overflows u32".to_owned()))?;
        let kl = u32::try_from(k_len)
            .map_err(|_| MovieRollError::Invariant("k_len overflows u32".to_owned()))?;
        let h_u = u32::try_from(heads_num)
            .map_err(|_| MovieRollError::Invariant("heads_num overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| MovieRollError::Invariant("head_dim overflows u32".to_owned()))?;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        #[cfg(feature = "cuda")]
        if self.rt.compute_capability() >= (8, 0) && q_len >= 16 && k_len >= 16 {
            let pipe = if head_dim <= 64 {
                &self.sdpa_fa2_d64_bf16
            } else {
                &self.sdpa_fa2_d128_bf16
            };
            batch.set_pipeline(pipe);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &ql);
            batch.set_bytes(5, &kl);
            batch.set_bytes(6, &h_u);
            batch.set_bytes(7, &d_u);
            batch.set_bytes(8, &scale);
            batch.dispatch_threadgroups((heads_num, q_len.div_ceil(64), 1), (128, 1, 1));
            return Ok(());
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if let Some(nax_fa2) = self.sdpa_fa2_nax_bf16.as_ref()
            && q_len >= 16
            && k_len >= 16
        {
            batch.set_pipeline(nax_fa2);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &ql);
            batch.set_bytes(5, &kl);
            batch.set_bytes(6, &h_u);
            batch.set_bytes(7, &d_u);
            batch.set_bytes(8, &scale);
            batch.dispatch_threadgroups((heads_num, q_len.div_ceil(64), 1), (128, 1, 1));
            return Ok(());
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if (head_dim == 64 || head_dim == 128) && q_len >= 16 && k_len >= 16 {
            batch.set_pipeline(&self.sdpa_fa2_bf16);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &ql);
            batch.set_bytes(5, &kl);
            batch.set_bytes(6, &h_u);
            batch.set_bytes(7, &d_u);
            batch.set_bytes(8, &scale);
            batch.dispatch_threadgroups((heads_num, q_len.div_ceil(32), 1), (128, 1, 1));
            return Ok(());
        }
        batch.set_pipeline(&self.sdpa_bf16);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, out);
        batch.set_bytes(4, &ql);
        batch.set_bytes(5, &kl);
        batch.set_bytes(6, &h_u);
        batch.set_bytes(7, &d_u);
        batch.set_bytes(8, &scale);
        batch.dispatch_threadgroups((q_len, heads_num, 1), (128, 1, 1));
        Ok(())
    }

    /// Applies Qwen2 1D RoPE in place over `[seq_len, heads, head_dim]` BF16.
    pub fn rope_1d_qwen_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        seq_len: usize,
        heads: usize,
        head_dim: usize,
        rope_theta: f32,
    ) -> Result<()> {
        let total = seq_len * heads * (head_dim / 2);
        if total == 0 {
            return Ok(());
        }
        let s_u = u32::try_from(seq_len)
            .map_err(|_| MovieRollError::Invariant("seq_len overflows u32".to_owned()))?;
        let h_u = u32::try_from(heads)
            .map_err(|_| MovieRollError::Invariant("heads overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| MovieRollError::Invariant("head_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.rope_1d_qwen_bf16);
        batch.set_slice(0, x);
        batch.set_bytes(1, &s_u);
        batch.set_bytes(2, &h_u);
        batch.set_bytes(3, &d_u);
        batch.set_bytes(4, &rope_theta);
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches causal GQA attention `mr_causal_gqa_bf16` for `Qwen2.5-VL-7B` prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 128 {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_causal_gqa_bf16 requires head_dim in 1..=128, got {head_dim}"
            )));
        }
        if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_causal_gqa_bf16 requires kv_heads > 0 dividing q_heads ({q_heads} / \
                 {kv_heads})"
            )));
        }
        let s_u = u32::try_from(seq_len)
            .map_err(|_| MovieRollError::Invariant("seq_len overflows u32".to_owned()))?;
        let qh_u = u32::try_from(q_heads)
            .map_err(|_| MovieRollError::Invariant("q_heads overflows u32".to_owned()))?;
        let kvh_u = u32::try_from(kv_heads)
            .map_err(|_| MovieRollError::Invariant("kv_heads overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| MovieRollError::Invariant("head_dim overflows u32".to_owned()))?;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        #[cfg(feature = "cuda")]
        if self.rt.compute_capability() >= (8, 0) && seq_len >= 16 {
            let pipe = if head_dim <= 64 {
                &self.causal_gqa_fa2_d64_bf16
            } else {
                &self.causal_gqa_fa2_d128_bf16
            };
            batch.set_pipeline(pipe);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &s_u);
            batch.set_bytes(5, &qh_u);
            batch.set_bytes(6, &kvh_u);
            batch.set_bytes(7, &d_u);
            batch.set_bytes(8, &scale);
            batch.dispatch_threadgroups((q_heads, seq_len.div_ceil(64), 1), (128, 1, 1));
            return Ok(());
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if let Some(nax_gqa) = self.causal_gqa_fa2_nax_bf16.as_ref()
            && seq_len >= 16
        {
            batch.set_pipeline(nax_gqa);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &s_u);
            batch.set_bytes(5, &qh_u);
            batch.set_bytes(6, &kvh_u);
            batch.set_bytes(7, &d_u);
            batch.set_bytes(8, &scale);
            batch.dispatch_threadgroups((q_heads, seq_len.div_ceil(64), 1), (128, 1, 1));
            return Ok(());
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if (head_dim == 64 || head_dim == 128) && seq_len >= 16 {
            batch.set_pipeline(&self.causal_gqa_fa2_bf16);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &s_u);
            batch.set_bytes(5, &qh_u);
            batch.set_bytes(6, &kvh_u);
            batch.set_bytes(7, &d_u);
            batch.set_bytes(8, &scale);
            batch.dispatch_threadgroups((q_heads, seq_len.div_ceil(32), 1), (128, 1, 1));
            return Ok(());
        }
        batch.set_pipeline(&self.causal_gqa_bf16);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, out);
        batch.set_bytes(4, &s_u);
        batch.set_bytes(5, &qh_u);
        batch.set_bytes(6, &kvh_u);
        batch.set_bytes(7, &d_u);
        batch.set_bytes(8, &scale);
        batch.dispatch_threadgroups((seq_len, q_heads, 1), (128, 1, 1));
        Ok(())
    }

    /// Dispatches VAE channel-last `RMS_norm` (`F.normalize(x) * sqrt(C) * gamma`) + optional
    /// swish.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        gamma: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        c_dim: usize,
        apply_swish: bool,
    ) -> Result<()> {
        if rows == 0 || c_dim == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(c_dim)
            .map_err(|_| MovieRollError::Invariant("c_dim overflows u32".to_owned()))?;
        let sw_u = u32::from(apply_swish);
        if matches!(c_dim, 128 | 256 | 512 | 1024)
            && x.offset().is_multiple_of(16)
            && gamma.offset().is_multiple_of(16)
            && out.offset().is_multiple_of(16)
            && let Ok(r_u) = u32::try_from(rows)
        {
            batch.set_pipeline(&self.vae_rmsnorm_warp_bf16);
            batch.set_slice(0, x);
            batch.set_slice(1, gamma);
            batch.set_slice(2, out);
            batch.set_bytes(3, &r_u);
            batch.set_bytes(4, &c_u);
            batch.set_bytes(5, &sw_u);
            batch.dispatch_threadgroups((rows.div_ceil(8), 1, 1), (256, 1, 1));
            return Ok(());
        }
        batch.set_pipeline(&self.vae_rmsnorm_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, gamma);
        batch.set_slice(2, out);
        batch.set_bytes(3, &c_u);
        batch.set_bytes(4, &sw_u);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dispatches tiled replicate-padded causal 3x3x3 im2col `[tile_rows, 27*C]` starting at
    /// `row_start` over channel-last `[T, H, W, C]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_im2col_causal_3d_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        cols: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        cache_t: usize,
        row_start: usize,
        tile_rows: usize,
    ) -> Result<()> {
        let total = tile_rows
            .checked_mul(27)
            .and_then(|v| v.checked_mul(c_in))
            .ok_or_else(|| MovieRollError::Invariant("vae_im2col tile size overflow".to_owned()))?;
        if total == 0 {
            return Ok(());
        }
        if total > u32::MAX as usize {
            return Err(MovieRollError::Invariant(format!(
                "vae_im2col tile thread count ({total}) exceeds u32::MAX; reduce tile_rows"
            )));
        }
        let t_u = u32::try_from(t_in)
            .map_err(|_| MovieRollError::Invariant("t_in overflows u32".to_owned()))?;
        let h_u = u32::try_from(h_in)
            .map_err(|_| MovieRollError::Invariant("h_in overflows u32".to_owned()))?;
        let w_u = u32::try_from(w_in)
            .map_err(|_| MovieRollError::Invariant("w_in overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_in)
            .map_err(|_| MovieRollError::Invariant("c_in overflows u32".to_owned()))?;
        let ct_u = u32::try_from(cache_t)
            .map_err(|_| MovieRollError::Invariant("cache_t overflows u32".to_owned()))?;
        let rs_u = u32::try_from(row_start)
            .map_err(|_| MovieRollError::Invariant("row_start overflows u32".to_owned()))?;
        let tr_u = u32::try_from(tile_rows)
            .map_err(|_| MovieRollError::Invariant("tile_rows overflows u32".to_owned()))?;
        let use_vec8 = c_in.is_multiple_of(8)
            && x.offset().is_multiple_of(16)
            && cols.offset().is_multiple_of(16)
            && cache.is_none_or(|c| c.offset().is_multiple_of(16));
        if use_vec8 {
            batch.set_pipeline(&self.vae_im2col_causal_3d_vec8_bf16);
        } else {
            batch.set_pipeline(&self.vae_im2col_causal_3d_bf16);
        }
        batch.set_slice(0, x);
        match cache {
            Some(c_slice) => batch.set_slice(1, c_slice),
            None => batch.set_buffer(1, &self.dummy_buf, 0),
        }
        batch.set_slice(2, cols);
        batch.set_bytes(3, &t_u);
        batch.set_bytes(4, &h_u);
        batch.set_bytes(5, &w_u);
        batch.set_bytes(6, &c_u);
        batch.set_bytes(7, &ct_u);
        batch.set_bytes(8, &rs_u);
        batch.set_bytes(9, &tr_u);
        let work_items = if use_vec8 { total / 8 } else { total };
        batch.dispatch_threadgroups((work_items.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }
}
