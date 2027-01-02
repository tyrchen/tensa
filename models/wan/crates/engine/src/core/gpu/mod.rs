//! Backend-neutral Metal / CUDA GPU runtime, FP8/BF16 linear wrapper, and custom Wan 2.2 kernel
//! dispatchers (`clade:DES-460`, §2.1–2.2).
#![forbid(unsafe_code)]

mod kernels;
mod linear;
mod lora_merge;

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, PodElement};
#[cfg(feature = "cuda")]
use tensa_core::{CudaSourceBundle, DeviceBuffer};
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
use tensa_ops::{SharedBf16Ops, SharedOpsLibrary};

pub use self::{
    linear::{PreloadedLinear, WanLinear},
    lora_merge::LoraMergeScratch,
};
use crate::core::error::Result;
#[cfg(feature = "cuda")]
use crate::core::error::WanError;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/wan_kernels_metallib.rs"));

/// Embedded CUDA source bundle for Wan 2.2 custom kernels.
#[cfg(feature = "cuda")]
pub const WAN_KERNELS_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
    name: "wan_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[(
        "wan_kernels.cu",
        include_str!("../../../cuda/wan_kernels.cu"),
    )],
};

/// Uniform parameter block for `wan_vae_conv3d_causal_f32` (matches MSL & CUDA struct layout 1:1).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WanConv3dParams {
    /// Input channels.
    pub c_in: u32,
    /// Output channels.
    pub c_out: u32,
    /// Input temporal frames.
    pub t_in: u32,
    /// Input height.
    pub h_in: u32,
    /// Input width.
    pub w_in: u32,
    /// Output temporal frames.
    pub t_out: u32,
    /// Output height.
    pub h_out: u32,
    /// Output width.
    pub w_out: u32,
    /// Temporal kernel size (`1` or `3`).
    pub kt: u32,
    /// Spatial kernel height (`1` or `3`).
    pub kh: u32,
    /// Spatial kernel width (`1` or `3`).
    pub kw: u32,
    /// Temporal stride (`1` or `2`).
    pub st: u32,
    /// Spatial height stride (`1` or `2`).
    pub sh: u32,
    /// Spatial width stride (`1` or `2`).
    pub sw: u32,
    /// Spatial height padding.
    pub pad_h: u32,
    /// Spatial width padding.
    pub pad_w: u32,
    /// Causal left temporal padding (`kt - 1` or `0`).
    pub pad_t_left: u32,
    /// Number of prefix frames supplied in `cache`.
    pub cache_t: u32,
    /// Whether `bias` is applied (`1`) or ignored (`0`).
    pub has_bias: u32,
}

/// Parameter struct for channel-last (`[T, H, W, C]` BF16) causal 3D im2col gather.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WanIm2Col3dParams {
    /// Input channels.
    pub c_in: u32,
    /// Input temporal length.
    pub t_in: u32,
    /// Input height.
    pub h_in: u32,
    /// Input width.
    pub w_in: u32,
    /// Output height.
    pub h_out: u32,
    /// Output width.
    pub w_out: u32,
    /// Starting output frame index for this strip.
    pub t_out_start: u32,
    /// Starting output row index for this strip.
    pub h_out_start: u32,
    /// Number of output `(t, h, w)` rows to gather in this strip.
    pub strip_rows: u32,
    /// Kernel temporal extent.
    pub kt: u32,
    /// Kernel height.
    pub kh: u32,
    /// Kernel width.
    pub kw: u32,
    /// Temporal stride.
    pub st: u32,
    /// Height stride.
    pub sh: u32,
    /// Width stride.
    pub sw: u32,
    /// Causal left temporal padding (`2 * pad_t` or `0`).
    pub pad_t_left: u32,
    /// Top height padding.
    pub pad_h_top: u32,
    /// Left width padding.
    pub pad_w_left: u32,
    /// Number of prefix frames supplied in `cache`.
    pub cache_t: u32,
}

/// Shared zeroed BF16 buffer width for affine-free LayerNorm routed via `adaln_modulate_bf16`.
const WAN_ZEROS_BF16_ELEMS: usize = 16_384;

/// Shared Metal / CUDA runtime holding compiled `tensa-ops` + Wan 2.2 custom kernels.
pub struct WanGpu {
    rt: ActiveRuntime,
    ops: SharedBf16Ops,
    dummy_buf: SharedBuffer,
    zeros_bf16: SharedBuffer,
    audio_infer_layer_norm_bf16: ActiveKernel,
    shared_adaln_modulate_bf16: ActiveKernel,
    adaln_modulate_bf16: ActiveKernel,
    gate_residual_bf16: ActiveKernel,
    rope_3d_bf16: ActiveKernel,
    sdpa_bf16: ActiveKernel,
    sdpa_fa2_d64: Option<ActiveKernel>,
    sdpa_fa2_d128: Option<ActiveKernel>,
    gelu_tanh_bf16: ActiveKernel,
    geglu_bf16: ActiveKernel,
    vae_rmsnorm_f32: ActiveKernel,
    vision_act_f32: ActiveKernel,
    add_scaled_f32: ActiveKernel,
    upsample_nearest_f32: ActiveKernel,
    vae_conv3d_causal_f32: ActiveKernel,
    im2col_3d_bf16: ActiveKernel,
    im2col_3d_vec8_bf16: ActiveKernel,
    vbf16_upsample_nearest_nhwc_fwd: ActiveKernel,
    time_unshuffle_2x_nhwc_bf16: ActiveKernel,
    vae_attn_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    vae_attn_fa2_bf16: ActiveKernel,
    infer_copy_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    fp8_add_bf16_inplace: ActiveKernel,
    /// Grow-only FP32 LSE scratch pool for `tensa-ops` FA2 SDPA dispatches (cleared by
    /// `clear_scratch()`; retaining previous entries avoids dropping a buffer bound to an
    /// in-flight `ScopedBatch` when sequence length grows mid-batch).
    fa2_lse_scratch: std::sync::Mutex<Vec<SharedBuffer>>,
    /// Reusable BF16 weight dequantization buffer for SM80 `dequant_fp8 -> cublasLt BF16`
    /// acceleration (allocated lazily only when `!has_native_fp8_tensor_cores()`, cleared by
    /// `clear_scratch()`).
    #[cfg(feature = "cuda")]
    fp8_w_scratch: std::sync::Mutex<Option<SharedBuffer>>,
}

impl std::fmt::Debug for WanGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WanGpu")
            .field("device", &self.device_name())
            .finish_non_exhaustive()
    }
}

impl WanGpu {
    /// Binds Wan 2.2 compute pipelines onto a shared [`ActiveBackend`] (Metal on macOS, CUDA on
    /// Linux).
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] if shader/NVRTC compilation or buffer allocation fails.
    pub fn from_shared(shared: Arc<ActiveBackend>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let rt = ActiveRuntime::from_shared(shared, &WAN_KERNELS_CUDA_BUNDLE)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ActiveRuntime::from_shared(shared, &WAN_KERNELS_METALLIB, "wan_sdpa_bf16")?;

        let shared_ops = SharedOpsLibrary::for_runtime(&rt)?;
        let ops = SharedBf16Ops::for_runtime(&rt)?;
        let dummy_buf = rt.alloc_device_buffer(64)?;
        let zeros_bf16 = rt.alloc_zeroed_device_buffer(WAN_ZEROS_BF16_ELEMS * 2)?;

        let audio_infer_layer_norm_bf16 = shared_ops.pipeline("audio_infer_layer_norm_bf16")?;
        let shared_adaln_modulate_bf16 = shared_ops.pipeline("adaln_modulate_bf16")?;
        let adaln_modulate_bf16 = rt.pipeline("wan_adaln_modulate_bf16")?;
        let gate_residual_bf16 = rt.pipeline("wan_gate_residual_bf16")?;
        let rope_3d_bf16 = rt.pipeline("wan_rope_3d_bf16")?;
        let sdpa_bf16 = rt.pipeline("wan_sdpa_bf16")?;
        let sdpa_fa2_d64 = shared_ops.pipeline("vbf16_mha_sdpa_fa2_d64_lse").ok();
        let sdpa_fa2_d128 = shared_ops.pipeline("vbf16_mha_sdpa_fa2_d128_lse").ok();
        let gelu_tanh_bf16 = rt.pipeline("wan_gelu_tanh_bf16")?;
        let geglu_bf16 = shared_ops.pipeline("geglu_bf16")?;
        let vae_rmsnorm_f32 = rt.pipeline("wan_vae_rmsnorm_f32")?;
        let vision_act_f32 = shared_ops.pipeline("vision_act_f32")?;
        let add_scaled_f32 = shared_ops.pipeline("add_scaled_f32")?;
        let upsample_nearest_f32 = shared_ops.pipeline("upsample_nearest_f32")?;
        let vae_conv3d_causal_f32 = rt.pipeline("wan_vae_conv3d_causal_f32")?;
        let im2col_3d_bf16 = rt.pipeline("wan_im2col_3d_bf16")?;
        let im2col_3d_vec8_bf16 = rt.pipeline("wan_im2col_3d_vec8_bf16")?;
        let vbf16_upsample_nearest_nhwc_fwd =
            shared_ops.pipeline("vbf16_upsample_nearest_nhwc_fwd")?;
        let time_unshuffle_2x_nhwc_bf16 = rt.pipeline("wan_time_unshuffle_2x_nhwc_bf16")?;
        let vae_attn_bf16 = rt.pipeline("wan_vae_attn_bf16")?;
        #[cfg(feature = "cuda")]
        let vae_attn_fa2_bf16 = rt.pipeline("wan_vae_attn_fa2_bf16")?;
        let infer_copy_bf16 = shared_ops.pipeline("infer_copy_bf16")?;
        #[cfg(feature = "cuda")]
        let fp8_add_bf16_inplace = rt.pipeline("wan_fp8_add_bf16_inplace")?;

        Ok(Self {
            rt,
            ops,
            dummy_buf,
            zeros_bf16,
            audio_infer_layer_norm_bf16,
            shared_adaln_modulate_bf16,
            adaln_modulate_bf16,
            gate_residual_bf16,
            rope_3d_bf16,
            sdpa_bf16,
            sdpa_fa2_d64,
            sdpa_fa2_d128,
            gelu_tanh_bf16,
            geglu_bf16,
            vae_rmsnorm_f32,
            vision_act_f32,
            add_scaled_f32,
            upsample_nearest_f32,
            vae_conv3d_causal_f32,
            im2col_3d_bf16,
            im2col_3d_vec8_bf16,
            vbf16_upsample_nearest_nhwc_fwd,
            time_unshuffle_2x_nhwc_bf16,
            vae_attn_bf16,
            #[cfg(feature = "cuda")]
            vae_attn_fa2_bf16,
            infer_copy_bf16,
            #[cfg(feature = "cuda")]
            fp8_add_bf16_inplace,
            fa2_lse_scratch: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "cuda")]
            fp8_w_scratch: std::sync::Mutex::new(None),
        })
    }

    /// Underlying shared [`ActiveBackend`].
    #[must_use]
    pub fn shared_backend(&self) -> Arc<ActiveBackend> {
        self.rt.shared_context()
    }

    /// Underlying [`ActiveRuntime`].
    #[must_use]
    pub const fn runtime(&self) -> &ActiveRuntime {
        &self.rt
    }

    /// Underlying [`SharedBf16Ops`].
    #[must_use]
    pub const fn ops(&self) -> &SharedBf16Ops {
        &self.ops
    }

    /// Device name reported by the active backend.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.rt.shared_context().device_name().to_owned()
    }

    /// Whether native Ada/Hopper+ FP8 Tensor Core `cublasLtMatmul` is active on this device.
    #[must_use]
    pub fn has_native_fp8_tensor_cores(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.rt.shared_context().supports_fp8_tensor_cores()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Allocates a device-resident GPU buffer of `bytes` from the stream-ordered device pool
    /// (`cuMemAllocAsync` / `cuMemFreeAsync` on CUDA, zero UVM page faults or device stalls).
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on allocation failure.
    pub fn alloc_buffer(&self, bytes: usize) -> Result<SharedBuffer> {
        Ok(self.rt.alloc_device_buffer(bytes.max(16))?)
    }

    /// Allocates a zero-initialized device-resident GPU buffer of `bytes`.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on allocation failure.
    pub fn alloc_zeroed_buffer(&self, bytes: usize) -> Result<SharedBuffer> {
        Ok(self.rt.alloc_zeroed_device_buffer(bytes.max(16))?)
    }

    /// Allocates and uploads a typed host slice into a device-resident GPU buffer via async DMA
    /// (`cuMemAllocAsync` + `cuMemcpyHtoDAsync` on CUDA).
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on allocation or upload failure.
    pub fn buffer_from_slice<T: PodElement>(&self, data: &[T]) -> Result<SharedBuffer> {
        if data.is_empty() {
            return self.alloc_buffer(16);
        }
        Ok(self.rt.device_buffer_from_slice(data)?)
    }

    /// Uploads a typed host slice into an existing GPU buffer via stream-ordered DMA.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on bounds mismatch or upload failure.
    pub fn write_device_slice<T: PodElement>(
        &self,
        buf: &mut SharedBuffer,
        data: &[T],
    ) -> Result<()> {
        Ok(self.rt.write_device_slice(buf, data)?)
    }

    /// Reads `count` raw bytes from `buf` starting at `byte_offset` into host memory.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on out-of-bounds or readback failure.
    pub fn read_device_u8(
        &self,
        buf: &SharedBuffer,
        byte_offset: usize,
        count: usize,
    ) -> Result<Vec<u8>> {
        let mut out = vec![0u8; count];
        self.rt.read_device_bytes_at(buf, byte_offset, &mut out)?;
        Ok(out)
    }

    /// Reads `count` `u16` elements from `buf` starting at `byte_offset` into host memory.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on out-of-bounds or readback failure.
    pub fn read_device_u16(
        &self,
        buf: &SharedBuffer,
        byte_offset: usize,
        count: usize,
    ) -> Result<Vec<u16>> {
        let raw = self.read_device_u8(buf, byte_offset, count * 2)?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect())
    }

    /// Reads `count` `f32` elements from `buf` starting at `byte_offset` into host memory.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on out-of-bounds or readback failure.
    pub fn read_device_f32(
        &self,
        buf: &SharedBuffer,
        byte_offset: usize,
        count: usize,
    ) -> Result<Vec<f32>> {
        let raw = self.read_device_u8(buf, byte_offset, count * 4)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }

    /// Uploads an `f32` slice converted to BF16 (`u16` bits) on GPU.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on allocation failure.
    pub fn buffer_from_f32_as_bf16(&self, data: &[f32]) -> Result<SharedBuffer> {
        let bits: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        self.buffer_from_slice(&bits)
    }

    /// Reads back a BF16 GPU buffer into a host `Vec<f32>`.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on out-of-bounds read.
    pub fn read_bf16_as_f32(&self, buf: &SharedBuffer, count: usize) -> Result<Vec<f32>> {
        let bits = self.read_device_u16(buf, 0, count)?;
        Ok(bits
            .into_iter()
            .map(|b| bf16::from_bits(b).to_f32())
            .collect())
    }

    /// Synchronizes all previously submitted asynchronous work on the active GPU stream.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on synchronization failure.
    pub fn sync(&self) -> Result<()> {
        let batch = self.begin_batch()?;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Releases any lazily-allocated internal GPU scratch buffers (e.g., SM80 FP8->BF16 weight
    /// dequantization staging) so VRAM reclaims cleanly to `0 MiB` on eviction.
    pub fn clear_scratch(&self) {
        if let Ok(mut guard) = self.fa2_lse_scratch.lock() {
            guard.clear();
        }
        #[cfg(feature = "cuda")]
        if let Ok(mut guard) = self.fp8_w_scratch.lock() {
            *guard = None;
        }
    }

    /// On SM80 GPUs without native FP8 Tensor Cores (e.g. A100), executes compute-bound FP8
    /// projections (`m >= 64`) via HBM-saturated 128-bit branchless FP8->BF16 dequantization
    /// (`~0.06–0.15 ms`) followed by `cublasLtMatmul` BF16 SASS Tensor Cores (`265+ TFLOP/s`)
    /// with device-pointer `alpha = scales[0]` and fused `BIAS` epilogue (zero host sync!).
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on GPU allocation or execution failure.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_sm80_fp8_via_cublaslt_bf16(
        &self,
        x_bf16: &SharedBuffer,
        weight_fp8: &SharedBuffer,
        scales: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y_bf16: &SharedBuffer,
        m: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<bool> {
        if self.has_native_fp8_tensor_cores()
            || m < 64
            || !in_features.is_multiple_of(8)
            || !out_features.is_multiple_of(8)
        {
            return Ok(false);
        }
        let count = out_features.checked_mul(in_features).ok_or_else(|| {
            WanError::InvalidInput("FP8 weight element count overflow".to_owned())
        })?;
        let need_bytes = count.checked_mul(2).ok_or_else(|| {
            WanError::InvalidInput("FP8 dequant scratch byte overflow".to_owned())
        })?;

        let mut guard = self
            .fp8_w_scratch
            .lock()
            .map_err(|_| WanError::InvalidInput("fp8_w_scratch mutex poisoned".to_owned()))?;
        let need_alloc = guard.as_ref().is_none_or(|b| b.byte_len() < need_bytes);
        if need_alloc {
            *guard = Some(self.alloc_buffer(need_bytes)?);
        }
        let w_bf16 = guard
            .as_ref()
            .ok_or_else(|| WanError::InvalidInput("missing fp8_w_scratch".to_owned()))?;

        let batch = self.begin_batch()?;
        self.ops.dequant_fp8_to_bf16_scaled(
            &batch,
            weight_fp8.as_slice(),
            scales,
            w_bf16.subslice(0, need_bytes)?,
            count,
        )?;
        let _ = batch.commit_async();

        let ran = self.shared_backend().try_cublaslt_bf16_gemm_bf16(
            x_bf16.inner().view(),
            w_bf16.inner().view(),
            bias.map(|b| b.inner().view()),
            y_bf16.inner().view(),
            m,
            out_features,
            in_features,
        )?;
        Ok(ran)
    }

    /// Encodes dense BF16 `y[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])` into `batch`.
    ///
    /// On SM80+ CUDA GPUs, compute-bound matrices (`m >= 64`, `k % 8 == 0`, `n % 8 == 0`, 16-byte
    /// aligned slices) flush `batch` asynchronously onto the active CUDA stream and execute via
    /// `cublasLtMatmul` BF16 SASS Tensor Cores (`265+ TFLOP/s` on A100) with fused `BIAS` epilogue.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on kernel or bounds failure.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_in_batch(
        &self,
        batch: &mut ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if m >= 64
            && k.is_multiple_of(8)
            && n.is_multiple_of(8)
            && x.offset().is_multiple_of(16)
            && y.offset().is_multiple_of(16)
            && let (Ok(x_bytes), Ok(y_bytes)) = (
                m.checked_mul(k).and_then(|v| v.checked_mul(2)).ok_or(()),
                m.checked_mul(n).and_then(|v| v.checked_mul(2)).ok_or(()),
            )
            && x_bytes <= x.len()
            && y_bytes <= y.len()
        {
            let prev = std::mem::replace(batch, self.begin_batch()?);
            let _ = prev.commit_async();
            let x_view = x.buffer().inner().slice(x.offset(), x_bytes)?;
            let y_view = y.buffer().inner().slice(y.offset(), y_bytes)?;
            let ran = self.shared_backend().try_cublaslt_bf16_gemm_bf16(
                x_view,
                weight.inner().view(),
                bias.map(|b| b.inner().view()),
                y_view,
                m,
                n,
                k,
            )?;
            if ran {
                return Ok(());
            }
        }

        self.ops
            .linear_bf16(batch, x, weight, bias, y, m, k, n, true)?;
        Ok(())
    }

    /// Opens a command batch on the active GPU queue/stream.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] if batch creation fails.
    pub fn begin_batch(&self) -> Result<ScopedBatch> {
        Ok(self.rt.begin_batch()?)
    }
}
