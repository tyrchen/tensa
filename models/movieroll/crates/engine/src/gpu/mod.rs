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
    split_qkv_qk_norm_bf16: ActiveKernel,
    rope_3d_bf16: ActiveKernel,
    gelu_tanh_bf16: ActiveKernel,
    gelu_tanh_vec8_bf16: ActiveKernel,
    dequant_i8_rowwise_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    dequant_i8_rowwise_vec4_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    quantize_rowwise_i8: ActiveKernel,
    #[cfg(feature = "cuda")]
    dequant_i32_to_bf16_epilogue: ActiveKernel,
    #[cfg(feature = "cuda")]
    dequant_i32_to_bf16_vec4_epilogue: ActiveKernel,
    sdpa_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sdpa_fa2_d128_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sdpa_fa2_d64_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    sdpa_fa2_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    sdpa_fa2_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    sdpa_sparge_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    gemm_nn_bf16_nax: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    vae_conv3d_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    sparge_pool_bf16: ActiveKernel,
    rope_1d_qwen_bf16: ActiveKernel,
    causal_gqa_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    causal_gqa_fa2_d128_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    causal_gqa_fa2_d64_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    causal_gqa_fa2_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    causal_gqa_fa2_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    qmv_i8_rowwise_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    qmm_i8_rowwise_bf16: ActiveKernel,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    qmm_i8_rowwise_nax_bf16: Option<ActiveKernel>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    qmm_i8_rowwise_nax_bm64_bf16: Option<ActiveKernel>,
    vae_rmsnorm_bf16: ActiveKernel,
    vae_rmsnorm_warp_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    vae_conv3d_tc_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    vae_conv3d_tc_fp8: ActiveKernel,
    vae_conv3d_out3_rgb24_u8: ActiveKernel,
    vae_im2col_causal_3d_bf16: ActiveKernel,
    vae_im2col_causal_3d_vec8_bf16: ActiveKernel,
    row_softmax_scale_bf16: ActiveKernel,
    layernorm_affine_bf16: ActiveKernel,
    add_row_bias_bf16: ActiveKernel,
    sdpa_bias_bf16: ActiveKernel,
    geglu_bf16: ActiveKernel,
    copy_bf16: ActiveKernel,
    vae_repeat_add_bf16: ActiveKernel,
    vae_upsample_dcae_bf16: ActiveKernel,
    vae_upsample_dcae_vec8_bf16: ActiveKernel,
    vae_downsample_2d_shortcut_bf16: ActiveKernel,
    vae_causal_attn_bf16: ActiveKernel,
    bf16_to_rgb24_u8: ActiveKernel,
    #[cfg(feature = "cuda")]
    adaln_modulate_quantize_i8: ActiveKernel,
    #[cfg(feature = "cuda")]
    gelu_tanh_quantize_i8: ActiveKernel,
    #[cfg(feature = "cuda")]
    dequant_i32_gelu_quantize_i8: ActiveKernel,
    #[cfg(feature = "cuda")]
    dequant_i32_gate_residual_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    qkv_i32_split_qknorm_rope_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sage_k_mean_part_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sage_quant_pool_q_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sage_quant_pool_k_bf16: ActiveKernel,
    sparge_select_kblocks: ActiveKernel,
    #[cfg(feature = "cuda")]
    sdpa_sage_i8_d128_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sage_v_absmax_part_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    sage_quant_pack_v_fp8: ActiveKernel,
    #[cfg(feature = "cuda")]
    sdpa_sage2_fp8_d128_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    dequant_fp8_rowwise_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    quantize_rowwise_fp8: ActiveKernel,
    #[cfg(feature = "cuda")]
    adaln_modulate_quantize_fp8: ActiveKernel,
    #[cfg(feature = "cuda")]
    dequant_bf16_to_bf16_vec4_epilogue: ActiveKernel,
    #[cfg(feature = "cuda")]
    dequant_bf16_gelu_quantize_fp8: ActiveKernel,
    #[cfg(feature = "cuda")]
    dequant_bf16_gate_residual_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    qkv_bf16_split_qknorm_rope_bf16: ActiveKernel,
    /// Constant `[1.0_f32]` device scalar used as unity per-tensor scale for cuBLASLt FP8 GEMMs
    /// (rowwise scaling is applied in our fused BF16 epilogues).
    #[cfg(feature = "cuda")]
    one_f32: SharedBuffer,
    /// Reusable double-buffered BF16 scratch for streaming rowwise INT8 -> BF16 dequantization
    /// (ping-ponged to avoid Metal command-encoder WAR hazard stalls across consecutive GEMMs).
    dequant_scratch: Mutex<[Option<SharedBuffer>; 2]>,
    dequant_slot: AtomicUsize,
    /// Reusable CUDA INT8 W8A8 dynamic activation + i32 accumulator scratch buffers.
    #[cfg(feature = "cuda")]
    int8_w8a8_scratch: Mutex<Option<Int8W8A8Scratch>>,
    /// Reusable CUDA Smooth-K SageAttention + SpargeAttn block-sparse scratch buffers.
    #[cfg(feature = "cuda")]
    sage_sparge_scratch: Mutex<Option<SageSpargeScratch>>,
    /// Reusable Metal SpargeAttn block-pooling and K-block selection scratch buffers.
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    metal_sparge_scratch: Mutex<Option<MetalSpargeScratch>>,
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
        let shared_ops = tensa_ops::SharedOpsLibrary::for_runtime(&rt)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let opt_pipe = |name| ops.supports_nax().then(|| rt.pipeline(name)).transpose();

        Ok(Self {
            dummy_buf: rt.alloc_device_buffer(64)?,
            adaln_modulate_bf16: rt.pipeline("mr_adaln_modulate_bf16")?,
            gate_residual_bf16: rt.pipeline("mr_gate_residual_bf16")?,
            gate_residual_vec8_bf16: rt.pipeline("mr_gate_residual_vec8_bf16")?,
            split_qkv_qk_norm_bf16: rt.pipeline("mr_split_qkv_qk_norm_bf16")?,
            rope_3d_bf16: rt.pipeline("mr_rope_3d_bf16")?,
            gelu_tanh_bf16: rt.pipeline("mr_gelu_tanh_bf16")?,
            gelu_tanh_vec8_bf16: rt.pipeline("mr_gelu_tanh_vec8_bf16")?,
            dequant_i8_rowwise_bf16: rt.pipeline("mr_dequant_i8_rowwise_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            dequant_i8_rowwise_vec4_bf16: rt.pipeline("mr_dequant_i8_rowwise_vec4_bf16")?,
            #[cfg(feature = "cuda")]
            quantize_rowwise_i8: rt.pipeline("mr_quantize_rowwise_i8")?,
            #[cfg(feature = "cuda")]
            dequant_i32_to_bf16_epilogue: rt.pipeline("mr_dequant_i32_to_bf16_epilogue")?,
            #[cfg(feature = "cuda")]
            dequant_i32_to_bf16_vec4_epilogue: rt
                .pipeline("mr_dequant_i32_to_bf16_vec4_epilogue")?,
            sdpa_bf16: rt.pipeline("mr_sdpa_bf16")?,
            #[cfg(feature = "cuda")]
            sdpa_fa2_d128_bf16: rt.pipeline("mr_sdpa_fa2_d128_bf16")?,
            #[cfg(feature = "cuda")]
            sdpa_fa2_d64_bf16: rt.pipeline("mr_sdpa_fa2_d64_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            sdpa_fa2_bf16: rt.pipeline("mr_sdpa_fa2_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            sdpa_fa2_nax_bf16: opt_pipe("mr_sdpa_fa2_nax_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            sdpa_sparge_nax_bf16: opt_pipe("mr_sdpa_sparge_nax_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            gemm_nn_bf16_nax: ops
                .supports_nax()
                .then(|| shared_ops.pipeline("bf16_gemm_nn_nax_bm64"))
                .transpose()?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            vae_conv3d_nax_bf16: opt_pipe("mr_vae_conv3d_nax_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            sparge_pool_bf16: rt.pipeline("mr_sparge_pool_bf16")?,
            rope_1d_qwen_bf16: rt.pipeline("mr_rope_1d_qwen_bf16")?,
            causal_gqa_bf16: rt.pipeline("mr_causal_gqa_bf16")?,
            #[cfg(feature = "cuda")]
            causal_gqa_fa2_d128_bf16: rt.pipeline("mr_causal_gqa_fa2_d128_bf16")?,
            #[cfg(feature = "cuda")]
            causal_gqa_fa2_d64_bf16: rt.pipeline("mr_causal_gqa_fa2_d64_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            causal_gqa_fa2_bf16: rt.pipeline("mr_causal_gqa_fa2_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            causal_gqa_fa2_nax_bf16: opt_pipe("mr_causal_gqa_fa2_nax_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            qmv_i8_rowwise_bf16: rt.pipeline("mr_qmv_i8_rowwise_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            qmm_i8_rowwise_bf16: rt.pipeline("mr_qmm_i8_rowwise_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            qmm_i8_rowwise_nax_bf16: opt_pipe("mr_qmm_i8_rowwise_nax_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            qmm_i8_rowwise_nax_bm64_bf16: opt_pipe("mr_qmm_i8_rowwise_nax_bm64_bf16")?,
            vae_rmsnorm_bf16: rt.pipeline("mr_vae_rmsnorm_bf16")?,
            vae_rmsnorm_warp_bf16: rt.pipeline("mr_vae_rmsnorm_warp_bf16")?,
            #[cfg(feature = "cuda")]
            vae_conv3d_tc_bf16: rt.pipeline("mr_vae_conv3d_tc_bf16")?,
            #[cfg(feature = "cuda")]
            vae_conv3d_tc_fp8: rt.pipeline("mr_vae_conv3d_tc_fp8")?,
            vae_conv3d_out3_rgb24_u8: rt.pipeline("mr_vae_conv3d_out3_rgb24_u8")?,
            vae_im2col_causal_3d_bf16: rt.pipeline("mr_vae_im2col_causal_3d_bf16")?,
            vae_im2col_causal_3d_vec8_bf16: rt.pipeline("mr_vae_im2col_causal_3d_vec8_bf16")?,
            row_softmax_scale_bf16: rt.pipeline("mr_row_softmax_scale_bf16")?,
            layernorm_affine_bf16: shared_ops.pipeline("audio_infer_layer_norm_bf16")?,
            add_row_bias_bf16: shared_ops.pipeline("bias_add_rows_bf16")?,
            sdpa_bias_bf16: rt.pipeline("mr_sdpa_bias_bf16")?,
            geglu_bf16: shared_ops.pipeline("geglu_bf16")?,
            copy_bf16: shared_ops.pipeline("infer_copy_bf16")?,
            vae_repeat_add_bf16: rt.pipeline("mr_vae_repeat_add_bf16")?,
            vae_upsample_dcae_bf16: rt.pipeline("mr_vae_upsample_dcae_bf16")?,
            vae_upsample_dcae_vec8_bf16: rt.pipeline("mr_vae_upsample_dcae_vec8_bf16")?,
            vae_downsample_2d_shortcut_bf16: rt.pipeline("mr_vae_downsample_2d_shortcut_bf16")?,
            vae_causal_attn_bf16: rt.pipeline("mr_vae_causal_attn_bf16")?,
            bf16_to_rgb24_u8: rt.pipeline("mr_bf16_to_rgb24_u8")?,
            #[cfg(feature = "cuda")]
            adaln_modulate_quantize_i8: rt.pipeline("mr_adaln_modulate_quantize_i8")?,
            #[cfg(feature = "cuda")]
            gelu_tanh_quantize_i8: rt.pipeline("mr_gelu_tanh_quantize_i8")?,
            #[cfg(feature = "cuda")]
            dequant_i32_gelu_quantize_i8: rt.pipeline("mr_dequant_i32_gelu_quantize_i8")?,
            #[cfg(feature = "cuda")]
            dequant_i32_gate_residual_bf16: rt.pipeline("mr_dequant_i32_gate_residual_bf16")?,
            #[cfg(feature = "cuda")]
            qkv_i32_split_qknorm_rope_bf16: rt.pipeline("mr_qkv_i32_split_qknorm_rope_bf16")?,
            #[cfg(feature = "cuda")]
            sage_k_mean_part_bf16: rt.pipeline("mr_sage_k_mean_part_bf16")?,
            #[cfg(feature = "cuda")]
            sage_quant_pool_q_bf16: rt.pipeline("mr_sage_quant_pool_q_bf16")?,
            #[cfg(feature = "cuda")]
            sage_quant_pool_k_bf16: rt.pipeline("mr_sage_quant_pool_k_bf16")?,
            sparge_select_kblocks: rt.pipeline("mr_sparge_select_kblocks")?,
            #[cfg(feature = "cuda")]
            sdpa_sage_i8_d128_bf16: rt.pipeline("mr_sdpa_sage_i8_d128_bf16")?,
            #[cfg(feature = "cuda")]
            sage_v_absmax_part_bf16: rt.pipeline("mr_sage_v_absmax_part_bf16")?,
            #[cfg(feature = "cuda")]
            sage_quant_pack_v_fp8: rt.pipeline("mr_sage_quant_pack_v_fp8")?,
            #[cfg(feature = "cuda")]
            sdpa_sage2_fp8_d128_bf16: rt.pipeline("mr_sdpa_sage2_fp8_d128_bf16")?,
            #[cfg(feature = "cuda")]
            dequant_fp8_rowwise_bf16: shared_ops.pipeline("fp8_e4m3_to_bf16")?,
            #[cfg(feature = "cuda")]
            quantize_rowwise_fp8: rt.pipeline("mr_quantize_rowwise_fp8")?,
            #[cfg(feature = "cuda")]
            adaln_modulate_quantize_fp8: rt.pipeline("mr_adaln_modulate_quantize_fp8")?,
            #[cfg(feature = "cuda")]
            dequant_bf16_to_bf16_vec4_epilogue: rt
                .pipeline("mr_dequant_bf16_to_bf16_vec4_epilogue")?,
            #[cfg(feature = "cuda")]
            dequant_bf16_gelu_quantize_fp8: rt.pipeline("mr_dequant_bf16_gelu_quantize_fp8")?,
            #[cfg(feature = "cuda")]
            dequant_bf16_gate_residual_bf16: rt.pipeline("mr_dequant_bf16_gate_residual_bf16")?,
            #[cfg(feature = "cuda")]
            qkv_bf16_split_qknorm_rope_bf16: rt.pipeline("mr_qkv_bf16_split_qknorm_rope_bf16")?,
            #[cfg(feature = "cuda")]
            one_f32: rt.device_buffer_from_slice(&[1.0_f32; 4])?,
            rt,
            ops,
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

    /// Returns `true` when SM89+/SM120 native FP8 E4M3 Tensor Core kernels are supported.
    #[must_use]
    pub fn supports_cuda_fp8_tensor_cores(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.rt.shared_context().supports_fp8_tensor_cores()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Returns `true` when SM80+ CUDA Tensor Core direct implicit-GEMM 3D Conv is available.
    #[must_use]
    pub fn supports_cuda_vae_tc_conv(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.rt.compute_capability() >= (8, 0)
        }
        #[cfg(not(feature = "cuda"))]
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
}
