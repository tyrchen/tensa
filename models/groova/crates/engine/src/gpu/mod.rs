//! Backend-neutral Metal / CUDA GPU runtime for `tensa-groova` (`clade:RFC-174`,
//! `clade:DES-597`).
//!
//! Binds `tensa-ops` `SharedBf16Ops` + `SharedF32Ops` (Metal 4.1 NAX / CUDA SM75-SM90+ Tensor
//! Cores & automatic `GraphCache` CUDA Graph replay) together with GroovaMusic's custom AOT Metal
//! shaders / NVRTC CUDA kernels onto a shared [`ActiveBackend`].

pub mod linear;
pub mod ops;
pub mod quant_cache;

use std::sync::Arc;

use half::bf16;
pub use linear::{LinearStorage, PackedEmbedding, PackedLinear, WeightLoader};
pub use quant_cache::{
    QUANT_GROUP_SIZE, QuantCache, f32_slice_to_bf16_bytes, quantize_f32_affine_g64,
};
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
use tensa_ops::{SharedBf16Ops, SharedF32Ops, SharedOpsLibrary};

use crate::core::error::Result;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/groova_kernels_metallib.rs"));

/// Embedded CUDA C++ source bundle for GroovaMusic custom kernels (NVRTC-compiled at load time).
#[cfg(feature = "cuda")]
pub const GROOVA_KERNELS_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
    name: "groova_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[(
        "groova_kernels.cu",
        include_str!("../../cuda/groova_kernels.cu"),
    )],
};

pub(crate) const SPLITKV_NUM_SPLITS: usize = 8;
const SPLITKV_MAX_HEADS: usize = 64;
const SPLITKV_MAX_HEAD_DIM: usize = 256;

/// Shared Metal / CUDA compute runtime holding compiled `tensa-ops` + GroovaMusic custom kernels.
pub struct GroovaGpu {
    rt: ActiveRuntime,
    bf16_ops: SharedBf16Ops,
    f32_ops: SharedF32Ops,
    pub(crate) dummy_buf: SharedBuffer,
    pub(crate) splitkv_partial_o: SharedBuffer,
    pub(crate) splitkv_partial_lse: SharedBuffer,
    pub(crate) split_qkv_rope_kv_bf16: ActiveKernel,
    pub(crate) nope_gqa_attn_bf16: ActiveKernel,
    pub(crate) nope_gqa_attn_fa2_tc_bf16: Option<ActiveKernel>,
    pub(crate) nope_splitkv_devlen_pass1_bf16: ActiveKernel,
    pub(crate) nope_splitkv_pass2_bf16: ActiveKernel,
    pub(crate) dit_sdpa_bf16: ActiveKernel,
    pub(crate) fused_rope_dit_sdpa_bf16: ActiveKernel,
    pub(crate) history_noise_bf16: ActiveKernel,
    pub(crate) pack_dit_cfg_bf16: ActiveKernel,
    pub(crate) slice_dit_tail_bf16: ActiveKernel,
    pub(crate) cfm_step_f32: ActiveKernel,
    pub(crate) fsq_tanh_round_bf16: ActiveKernel,
    pub(crate) concat_channels_bf16: ActiveKernel,
    pub(crate) copy_bf16: ActiveKernel,
    pub(crate) shift_history_f32: ActiveKernel,
    pub(crate) devpos_add_u32: ActiveKernel,
    pub(crate) zero_u32: ActiveKernel,
    pub(crate) im2col_1d_f32: ActiveKernel,
    pub(crate) conv1d_f32: ActiveKernel,
    pub(crate) conv_transpose1d_tiled_f32: ActiveKernel,
    pub(crate) conv_transpose1d_f32: ActiveKernel,
    pub(crate) kaiser_act1d_f32: ActiveKernel,
    pub(crate) add_scaled_f32: ActiveKernel,
    pub(crate) final_bound_f32: ActiveKernel,
}

impl std::fmt::Debug for GroovaGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroovaGpu")
            .field("device", &self.device_name())
            .field("nax", &self.supports_nax())
            .finish_non_exhaustive()
    }
}

impl GroovaGpu {
    /// Opens a standalone GPU runtime on the default Metal or CUDA device.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] if no device is available or shader compilation fails.
    pub fn new() -> Result<Self> {
        #[cfg(feature = "cuda")]
        let rt = ActiveRuntime::open(&GROOVA_KERNELS_CUDA_BUNDLE)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ActiveRuntime::open(
            &GROOVA_KERNELS_METALLIB,
            "groova_dit_sdpa_bf16",
            Some("GROOVA_METAL_TIER"),
        )?;
        Self::from_runtime(rt)
    }

    /// Binds GroovaMusic compute pipelines onto an already-open shared [`ActiveBackend`] (used by
    /// `tensa serve` so all models share one GPU context and memory tracker).
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] if library loading or pipeline compilation fails.
    pub fn from_shared(shared: Arc<ActiveBackend>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let rt = ActiveRuntime::from_shared(shared, &GROOVA_KERNELS_CUDA_BUNDLE)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt =
            ActiveRuntime::from_shared(shared, &GROOVA_KERNELS_METALLIB, "groova_dit_sdpa_bf16")?;
        Self::from_runtime(rt)
    }

    fn from_runtime(rt: ActiveRuntime) -> Result<Self> {
        let shared_ops = SharedOpsLibrary::for_runtime(&rt)?;
        let bf16_ops = SharedBf16Ops::for_runtime(&rt)?;
        let f32_ops = SharedF32Ops::for_runtime(&rt)?;
        let dummy_buf = rt.alloc_device_buffer(64)?;
        let splitkv_partial_o = rt.alloc_device_buffer(
            SPLITKV_MAX_HEADS * SPLITKV_NUM_SPLITS * SPLITKV_MAX_HEAD_DIM * 4,
        )?;
        let splitkv_partial_lse =
            rt.alloc_device_buffer(SPLITKV_MAX_HEADS * SPLITKV_NUM_SPLITS * 2 * 4)?;

        Ok(Self {
            split_qkv_rope_kv_bf16: rt.pipeline("groova_split_qkv_rope_kv_bf16")?,
            nope_gqa_attn_bf16: shared_ops.pipeline("nope_gqa_attn_bf16")?,
            nope_gqa_attn_fa2_tc_bf16: shared_ops.pipeline("nope_gqa_attn_fa2_tc_bf16").ok(),
            nope_splitkv_devlen_pass1_bf16: shared_ops
                .pipeline("nope_gqa_decode_splitkv_devlen_pass1_bf16")?,
            nope_splitkv_pass2_bf16: shared_ops.pipeline("nope_gqa_decode_splitkv_pass2_bf16")?,
            dit_sdpa_bf16: rt.pipeline("groova_dit_sdpa_bf16")?,
            fused_rope_dit_sdpa_bf16: rt.pipeline("groova_fused_rope_dit_sdpa_bf16")?,
            history_noise_bf16: rt.pipeline("groova_history_noise_bf16")?,
            pack_dit_cfg_bf16: rt.pipeline("groova_pack_dit_cfg_bf16")?,
            slice_dit_tail_bf16: rt.pipeline("groova_slice_dit_tail_bf16")?,
            cfm_step_f32: rt.pipeline("groova_cfm_step_f32")?,
            fsq_tanh_round_bf16: rt.pipeline("groova_fsq_tanh_round_bf16")?,
            concat_channels_bf16: shared_ops.pipeline("vbf16_concat_channels_nhwc")?,
            copy_bf16: shared_ops.pipeline("infer_copy_bf16")?,
            shift_history_f32: rt.pipeline("groova_shift_history_f32")?,
            devpos_add_u32: rt.pipeline("groova_devpos_add_u32")?,
            zero_u32: shared_ops.pipeline("zero_u32")?,
            im2col_1d_f32: rt.pipeline("groova_im2col_1d_f32")?,
            conv1d_f32: rt.pipeline("groova_conv1d_f32")?,
            conv_transpose1d_tiled_f32: rt.pipeline("groova_conv_transpose1d_tiled_f32")?,
            conv_transpose1d_f32: rt.pipeline("groova_conv_transpose1d_f32")?,
            kaiser_act1d_f32: rt.pipeline("groova_kaiser_act1d_f32")?,
            add_scaled_f32: shared_ops.pipeline("add_scaled_f32")?,
            final_bound_f32: rt.pipeline("groova_final_bound_f32")?,
            rt,
            bf16_ops,
            f32_ops,
            dummy_buf,
            splitkv_partial_o,
            splitkv_partial_lse,
        })
    }

    /// Underlying shared [`ActiveBackend`] handle.
    #[must_use]
    pub fn backend(&self) -> Arc<ActiveBackend> {
        self.rt.shared_context()
    }

    /// Shared BF16 + MLX affine Q8/Q4 ops (`tensa-ops`).
    #[must_use]
    pub const fn bf16(&self) -> &SharedBf16Ops {
        &self.bf16_ops
    }

    /// Shared FP32 ops (`tensa-ops`, including Metal 4 NAX `f32_gemm_nax`).
    #[must_use]
    pub const fn f32_ops(&self) -> &SharedF32Ops {
        &self.f32_ops
    }

    /// Human-readable GPU device name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.rt.backend().device_name().to_owned()
    }

    /// Whether Metal 4 NAX matrix ops are active.
    #[must_use]
    pub fn supports_nax(&self) -> bool {
        self.bf16_ops.supports_nax()
    }

    /// Currently allocated GPU bytes on the shared backend.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.rt.backend().current_allocated_bytes()
    }

    /// Opens a new command batch (automatically eligible for `tensa-cuda` `GraphCache` replay).
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] if command buffer creation fails.
    pub fn begin_batch(&self) -> Result<ScopedBatch> {
        Ok(self.rt.begin_batch()?)
    }

    /// Allocates an uninitialized device buffer of `byte_len` bytes (minimum 16 bytes).
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on allocation failure.
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<SharedBuffer> {
        Ok(self.rt.alloc_device_buffer(byte_len.max(16))?)
    }

    /// Allocates a zero-initialized device buffer of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on allocation failure.
    pub fn alloc_zeroed(&self, byte_len: usize) -> Result<SharedBuffer> {
        Ok(self.rt.alloc_zeroed_device_buffer(byte_len.max(16))?)
    }

    /// Uploads raw bytes into a GPU [`SharedBuffer`].
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on upload failure.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<SharedBuffer> {
        if bytes.is_empty() {
            return self.alloc_zeroed(16);
        }
        Ok(self.rt.device_buffer_from_slice(bytes)?)
    }

    /// Uploads a typed [`PodElement`] slice into a GPU [`SharedBuffer`].
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on upload failure.
    pub fn buffer_from_slice<T: PodElement>(&self, data: &[T]) -> Result<SharedBuffer> {
        if data.is_empty() {
            return self.alloc_zeroed(16);
        }
        Ok(self.rt.device_buffer_from_slice(data)?)
    }

    /// Converts an `f32` slice to BF16 and uploads it into a GPU [`SharedBuffer`].
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on upload failure.
    pub fn buffer_from_f32_as_bf16(&self, data: &[f32]) -> Result<SharedBuffer> {
        let bytes = f32_slice_to_bf16_bytes(data);
        self.buffer_from_bytes(&bytes)
    }

    /// Overwrites an existing device buffer starting at offset 0 with typed elements
    /// (`Placement::Device` safe on both Metal and CUDA).
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on out-of-bounds or transfer failure.
    pub fn write_slice<T: Copy>(&self, buf: &mut SharedBuffer, data: &[T]) -> Result<()> {
        if !data.is_empty() {
            self.rt.write_device_slice(buf, data)?;
        }
        Ok(())
    }

    /// Reads `len` `f32` values starting at `byte_offset` back from a GPU buffer
    /// (`Placement::Device` safe on both Metal and CUDA).
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on transfer failure.
    pub fn read_f32(&self, buf: &SharedBuffer, byte_offset: usize, len: usize) -> Result<Vec<f32>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; len * 4];
        self.rt.read_device_bytes_at(buf, byte_offset, &mut raw)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    /// Reads `len` `u16` values starting at `byte_offset` back from a GPU buffer.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on transfer failure.
    pub fn read_u16(&self, buf: &SharedBuffer, byte_offset: usize, len: usize) -> Result<Vec<u16>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; len * 2];
        self.rt.read_device_bytes_at(buf, byte_offset, &mut raw)?;
        let (chunks, _) = raw.as_chunks::<2>();
        Ok(chunks.iter().map(|c| u16::from_le_bytes(*c)).collect())
    }

    /// Reads `len` `u32` values starting at `byte_offset` back from a GPU buffer.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on transfer failure.
    pub fn read_u32(&self, buf: &SharedBuffer, byte_offset: usize, len: usize) -> Result<Vec<u32>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; len * 4];
        self.rt.read_device_bytes_at(buf, byte_offset, &mut raw)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    /// Reads `len` BF16 elements from `buf` and converts them to `Vec<f32>`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on transfer failure.
    pub fn read_bf16_as_f32(&self, buf: &SharedBuffer, len: usize) -> Result<Vec<f32>> {
        let raw_u16 = self.read_u16(buf, 0, len)?;
        Ok(raw_u16
            .into_iter()
            .map(|bits| bf16::from_bits(bits).to_f32())
            .collect())
    }
}
