//! Native GPU context wrapper over [`tensa_model_kit::runtime::BackendRuntime`]
//! (`clade:DES-401`, `clade:RFC-109`).

use std::sync::{Arc, Mutex};

pub use tensa_core::ResidencySet;
use tensa_core::{KernelLibrary, Placement};
use tensa_model_kit::runtime::BackendRuntime;
pub use tensa_model_kit::runtime::{
    ActiveBackendResidencySet as MetalResidencySet, ActiveDeviceContext as DeviceContext,
    ActiveKernel as ComputePipeline,
};
use tensa_ops::{
    ActivationDType, SharedAudioInferOps, SharedDenseBf16Ops, SharedInferOps, SharedNopeAttnOps,
    SharedOpsLibrary, SharedQuantOps, SharedVisionBf16TrainOps,
};

use crate::metal_runtime::{
    arena::ScratchArena,
    buffer::{MetalBuffer, StorageMode},
    encoder::CommandBatch,
    error::Result,
};

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/unlimited_svg_metallib.rs"));

/// Embedded NVRTC CUDA C++ source bundle for Unlimited-SVG's model-unique compute kernels.
/// Core dense/quantized, RoPE/attention, sampler, LayerNorm, im2col, CLIP FlashAttention, exact
/// GELU, and channel-concat kernels are shared via `tensa-ops`.
#[cfg(feature = "cuda")]
pub const UNLIMITED_SVG_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "unlimited_svg_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[
        ("vision_ops.cu", include_str!("../../cuda/vision_ops.cu")),
        ("moe_ops.cu", include_str!("../../cuda/moe_ops.cu")),
    ],
};

/// Maximum static position ramp length (`0..POS_RAMP_LEN`) pre-allocated for zero-allocation
/// prefill RoPE/KV-scatter index slicing.
pub(crate) const POS_RAMP_LEN: usize = 16_384;

/// Maximum zero-bias width pre-allocated for in-place exact GELU via `SharedAudioInferOps`.
pub(crate) const ZERO_BIAS_LEN: usize = 4_096;

/// Pre-allocated small fixed-address scratch buffers shared across `tensa-ops` dispatches.
#[derive(Debug)]
pub(crate) struct SharedOpScratch {
    /// Monotonic `u32` ramp `[0, 1, ..., POS_RAMP_LEN - 1]` for RoPE + KV scatter offsets.
    pub(crate) pos_ramp_u32: MetalBuffer,
    /// Zero-filled BF16 bias buffer `[ZERO_BIAS_LEN]` for bias-free exact GELU dispatch.
    pub(crate) zero_bias_bf16: MetalBuffer,
    /// Host-visible 64-slot `f32` ring buffer + cursor for `sample_top_k_top_p_bf16` uniform draws
    /// (supports up to 64 back-to-back stochastic draws within one command batch without
    /// clobbering).
    pub(crate) sample_u_ring: Mutex<(MetalBuffer, usize)>,
    /// Dummy 1-element `f32` logprob output slot for `sample_top_k_top_p_bf16`.
    pub(crate) sample_dummy_lp: MetalBuffer,
    /// Dummy 1-element `f32` entropy output slot for `sample_top_k_top_p_bf16`.
    pub(crate) sample_dummy_ent: MetalBuffer,
    /// Split-KV LSE scratch `[<= 32 heads, <= 64 splits, 2]` FP32 for `SharedNopeAttnOps`.
    pub(crate) splitkv_lse: MetalBuffer,
    /// Scratch buffer `[<= 16 tokens, 3 * 1280]` BF16 for legacy split-Q/K/V RoPE wrapper.
    pub(crate) rope_qkv_scratch: MetalBuffer,
    /// Scratch buffer `[<= 16 tokens, 2 * 1280]` BF16 for intermediate Q|K concat.
    pub(crate) rope_qk_scratch: MetalBuffer,
}

/// Pre-compiled shared `tensa-ops` SwiGLU MoE pipelines (`moe_swiglu.{metal,cu}`) replacing
/// Unlimited-SVG's duplicated BF16/Q4 decode MoE kernels (`clade:RFC-175`).
#[derive(Debug)]
pub(crate) struct SharedMoeDecodePipelines {
    pub(crate) gate_up_bf16: ComputePipeline,
    pub(crate) gate_up_q4: ComputePipeline,
    pub(crate) down_reduce_bf16: ComputePipeline,
    pub(crate) down_reduce_q4: ComputePipeline,
    /// Pre-allocated fixed-address scratch `[<= 102, 1280]` BF16 for zero-allocation residual add.
    pub(crate) reduce_scratch: MetalBuffer,
}

/// Top-level native GPU execution context for Unlimited-SVG backed by a shared [`DeviceContext`]
/// and an isolated shader library.
#[derive(Debug)]
pub struct MetalContext {
    runtime: BackendRuntime<DeviceContext>,
    shared_dense: SharedDenseBf16Ops<DeviceContext>,
    shared_quant: SharedQuantOps<DeviceContext>,
    shared_infer: SharedInferOps<DeviceContext>,
    shared_audio_infer: SharedAudioInferOps<DeviceContext>,
    shared_nope: SharedNopeAttnOps<DeviceContext>,
    shared_vision_bf16: SharedVisionBf16TrainOps<DeviceContext>,
    sample_top_k_top_p: ComputePipeline,
    shared_moe_decode: SharedMoeDecodePipelines,
    shared_scratch: SharedOpScratch,
}

impl MetalContext {
    /// Initializes a standalone GPU context and loads the embedded Unlimited-SVG kernel library.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError`] if no GPU device is present or the embedded
    /// library fails to load.
    pub fn new() -> Result<Self> {
        Self::from_shared(BackendRuntime::<DeviceContext>::open_default_device()?)
    }

    /// Attaches Unlimited-SVG's embedded shader library onto an existing shared [`DeviceContext`]
    /// so all `tensa` models share one GPU device and queue/stream.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError`] if the embedded shader library fails to load.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let runtime = BackendRuntime::from_shared_cuda_bundle(
            shared,
            &UNLIMITED_SVG_CUDA_BUNDLE,
            "Unlimited-SVG",
        )?;
        #[cfg(not(feature = "cuda"))]
        let runtime =
            BackendRuntime::from_shared_metallib(shared, &UNLIMITED_SVG_METALLIB, "Unlimited-SVG")?;
        let ops_lib = SharedOpsLibrary::load(Arc::clone(runtime.shared()))?;
        let shared_dense = runtime.load_dense_bf16_ops(ops_lib.library())?;
        let shared_quant = runtime.load_quant_ops(ops_lib.library())?;
        let lib = ops_lib.library();
        let shared_infer = SharedInferOps::from_library(lib, ActivationDType::Bf16)?;
        let shared_audio_infer = SharedAudioInferOps::from_library(lib, ActivationDType::Bf16)?;
        let shared_nope = SharedNopeAttnOps::from_library(lib)?;
        let shared_vision_bf16 =
            SharedVisionBf16TrainOps::from_library(runtime.shared().as_ref(), lib)?;
        let sample_top_k_top_p = lib.kernel("sample_top_k_top_p_bf16")?;
        let shared_moe_decode = SharedMoeDecodePipelines {
            gate_up_bf16: lib.kernel("moe_swiglu_gate_up_bf16")?,
            gate_up_q4: lib.kernel("moe_swiglu_gate_up_q4")?,
            down_reduce_bf16: lib.kernel("moe_swiglu_down_reduce_bf16")?,
            down_reduce_q4: lib.kernel("moe_swiglu_down_reduce_q4")?,
            reduce_scratch: runtime.alloc_buffer(256 * 1024, Placement::Device)?,
        };
        let ramp: Vec<u32> = (0..POS_RAMP_LEN as u32).collect();
        let zeros = vec![0u16; ZERO_BIAS_LEN];
        let shared_scratch = SharedOpScratch {
            pos_ramp_u32: runtime.buffer_from_slice(&ramp)?,
            zero_bias_bf16: runtime.buffer_from_slice(&zeros)?,
            sample_u_ring: Mutex::new((runtime.buffer_from_slice(&[0.0f32; 64])?, 0)),
            sample_dummy_lp: runtime.alloc_buffer(4, Placement::Device)?,
            sample_dummy_ent: runtime.alloc_buffer(4, Placement::Device)?,
            splitkv_lse: runtime.alloc_buffer(32 * 64 * 2 * 4, Placement::Device)?,
            rope_qkv_scratch: runtime.alloc_buffer(16 * 3 * 1280 * 2, Placement::Device)?,
            rope_qk_scratch: runtime.alloc_buffer(16 * 2 * 1280 * 2, Placement::Device)?,
        };
        Ok(Self {
            runtime,
            shared_dense,
            shared_quant,
            shared_infer,
            shared_audio_infer,
            shared_nope,
            shared_vision_bf16,
            sample_top_k_top_p,
            shared_moe_decode,
            shared_scratch,
        })
    }

    pub(crate) const fn shared_moe_decode(&self) -> &SharedMoeDecodePipelines {
        &self.shared_moe_decode
    }

    pub(crate) const fn shared_infer(&self) -> &SharedInferOps<DeviceContext> {
        &self.shared_infer
    }

    pub(crate) const fn shared_audio_infer(&self) -> &SharedAudioInferOps<DeviceContext> {
        &self.shared_audio_infer
    }

    pub(crate) const fn shared_nope(&self) -> &SharedNopeAttnOps<DeviceContext> {
        &self.shared_nope
    }

    pub(crate) const fn shared_vision_bf16(&self) -> &SharedVisionBf16TrainOps<DeviceContext> {
        &self.shared_vision_bf16
    }

    pub(crate) const fn sample_top_k_top_p_kernel(&self) -> &ComputePipeline {
        &self.sample_top_k_top_p
    }

    pub(crate) const fn shared_scratch(&self) -> &SharedOpScratch {
        &self.shared_scratch
    }

    /// Pre-compiled shared dense BF16 compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_dense(&self) -> &SharedDenseBf16Ops<DeviceContext> {
        &self.shared_dense
    }

    /// Pre-compiled shared MLX affine quantized compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_quant(&self) -> &SharedQuantOps<DeviceContext> {
        &self.shared_quant
    }

    /// Shared underlying [`DeviceContext`].
    #[must_use]
    pub const fn shared(&self) -> &Arc<DeviceContext> {
        self.runtime.shared()
    }

    /// Host GPU name (e.g. `"Apple M5 Pro"` or `"NVIDIA H100"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.runtime.device_name()
    }

    /// Embedded shader library size in bytes (AOT `.metallib` or NVRTC source bundle).
    #[must_use]
    pub const fn aot_metallib_bytes(&self) -> usize {
        self.runtime.library_bytes()
    }

    /// Current GPU memory allocated by this device in bytes.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.runtime.current_allocated_bytes()
    }

    /// Recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.runtime.recommended_max_working_set_bytes()
    }

    /// Allocates a [`MetalBuffer`] on this device.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn alloc_buffer(&self, len_bytes: usize, mode: StorageMode) -> Result<MetalBuffer> {
        Ok(self
            .runtime
            .alloc_buffer(len_bytes, mode.into_placement())?)
    }

    /// Allocates a [`StorageMode::Shared`] buffer populated from `data`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        Ok(self.runtime.buffer_from_slice(data)?)
    }

    /// Allocates a static 256-byte-aligned [`ScratchArena`].
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn alloc_arena(&self, capacity_bytes: usize, mode: StorageMode) -> Result<ScratchArena> {
        Ok(ScratchArena::new(
            self.runtime.shared().as_ref(),
            capacity_bytes,
            mode.into_placement(),
        )?)
    }

    /// Returns `true` when Apple Silicon Metal 4 NAX tensor ops are available.
    #[must_use]
    pub fn has_nax(&self) -> bool {
        self.runtime.has_nax()
    }

    /// Opens a single-encoder serial [`CommandBatch`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        Ok(self.runtime.begin_batch()?)
    }

    /// Opens an unretained serial [`CommandBatch`] (zero Metal reference-counting overhead).
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_unretained_batch(&self) -> Result<CommandBatch> {
        Ok(self.runtime.begin_unretained_batch()?)
    }

    /// Opens a single-encoder concurrent [`CommandBatch`] with optional unretained references.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_concurrent_batch(&self, unretained: bool) -> Result<CommandBatch> {
        Ok(self.runtime.begin_concurrent_batch(unretained)?)
    }

    /// Looks up or compiles a named compute kernel from Unlimited-SVG's isolated shader library.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::Pipeline`] if the function does not exist or
    /// fails compilation.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        Ok(self.runtime.kernel(name)?)
    }

    /// Wires all supplied buffers onto the device residency set / prefetches to CUDA device.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] if residency wiring fails.
    pub fn create_residency_set(&self, buffers: &[&MetalBuffer]) -> Result<MetalResidencySet> {
        Ok(self.runtime.wire_buffers(buffers)?)
    }
}
