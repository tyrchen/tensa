//! Backend-neutral Metal / CUDA GPU runtime, FP8/BF16 linear wrapper, and custom Wan 2.2 kernel
//! dispatchers (`clade:DES-460`, §2.1–2.2).
#![forbid(unsafe_code)]

use std::sync::Arc;

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, PodElement, SafetensorsRepo, quantize_f32_to_f8e4m3_per_tensor};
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
use tensa_ops::SharedBf16Ops;

use crate::core::{
    error::{Result, WanError},
    lora::WanLoraSet,
};

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/wan_kernels_metallib.rs"));

/// Embedded CUDA source bundle for Wan 2.2 custom kernels.
#[cfg(feature = "cuda")]
pub const WAN_KERNELS_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
    name: "wan_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[("wan_kernels.cu", include_str!("../../cuda/wan_kernels.cu"))],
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

/// Shared Metal / CUDA runtime holding compiled `tensa-ops` + Wan 2.2 custom kernels.
pub struct WanGpu {
    rt: ActiveRuntime,
    ops: SharedBf16Ops,
    dummy_buf: SharedBuffer,
    layernorm_bf16: ActiveKernel,
    adaln_modulate_bf16: ActiveKernel,
    gate_residual_bf16: ActiveKernel,
    rmsnorm_bf16: ActiveKernel,
    rope_3d_bf16: ActiveKernel,
    sdpa_bf16: ActiveKernel,
    sdpa_fa2_bf16: ActiveKernel,
    gelu_tanh_bf16: ActiveKernel,
    gated_gelu_bf16: ActiveKernel,
    add_bf16: ActiveKernel,
    vae_rmsnorm_f32: ActiveKernel,
    vae_silu_f32: ActiveKernel,
    vae_add_f32: ActiveKernel,
    vae_upsample2d_f32: ActiveKernel,
    vae_conv3d_causal_f32: ActiveKernel,
    im2col_3d_bf16: ActiveKernel,
    im2col_3d_vec8_bf16: ActiveKernel,
    upsample_2x_nhwc_bf16: ActiveKernel,
    time_unshuffle_2x_nhwc_bf16: ActiveKernel,
    vae_attn_bf16: ActiveKernel,
    #[cfg(feature = "cuda")]
    vae_attn_fa2_bf16: ActiveKernel,
    copy_u16: ActiveKernel,
    #[cfg(feature = "cuda")]
    fp8_add_bf16_inplace: ActiveKernel,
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

        let ops = SharedBf16Ops::for_runtime(&rt)?;
        let dummy_buf = rt.alloc_device_buffer(64)?;

        let layernorm_bf16 = rt.pipeline("wan_layernorm_bf16")?;
        let adaln_modulate_bf16 = rt.pipeline("wan_adaln_modulate_bf16")?;
        let gate_residual_bf16 = rt.pipeline("wan_gate_residual_bf16")?;
        let rmsnorm_bf16 = rt.pipeline("wan_rmsnorm_bf16")?;
        let rope_3d_bf16 = rt.pipeline("wan_rope_3d_bf16")?;
        let sdpa_bf16 = rt.pipeline("wan_sdpa_bf16")?;
        let sdpa_fa2_bf16 = rt.pipeline("wan_sdpa_fa2_bf16")?;
        let gelu_tanh_bf16 = rt.pipeline("wan_gelu_tanh_bf16")?;
        let gated_gelu_bf16 = rt.pipeline("wan_gated_gelu_bf16")?;
        let add_bf16 = rt.pipeline("wan_add_bf16")?;
        let vae_rmsnorm_f32 = rt.pipeline("wan_vae_rmsnorm_f32")?;
        let vae_silu_f32 = rt.pipeline("wan_vae_silu_f32")?;
        let vae_add_f32 = rt.pipeline("wan_vae_add_f32")?;
        let vae_upsample2d_f32 = rt.pipeline("wan_vae_upsample2d_nearest_f32")?;
        let vae_conv3d_causal_f32 = rt.pipeline("wan_vae_conv3d_causal_f32")?;
        let im2col_3d_bf16 = rt.pipeline("wan_im2col_3d_bf16")?;
        let im2col_3d_vec8_bf16 = rt.pipeline("wan_im2col_3d_vec8_bf16")?;
        let upsample_2x_nhwc_bf16 = rt.pipeline("wan_upsample_2x_nhwc_bf16")?;
        let time_unshuffle_2x_nhwc_bf16 = rt.pipeline("wan_time_unshuffle_2x_nhwc_bf16")?;
        let vae_attn_bf16 = rt.pipeline("wan_vae_attn_bf16")?;
        #[cfg(feature = "cuda")]
        let vae_attn_fa2_bf16 = rt.pipeline("wan_vae_attn_fa2_bf16")?;
        let copy_u16 = rt.pipeline("wan_copy_u16")?;
        #[cfg(feature = "cuda")]
        let fp8_add_bf16_inplace = rt.pipeline("wan_fp8_add_bf16_inplace")?;

        Ok(Self {
            rt,
            ops,
            dummy_buf,
            layernorm_bf16,
            adaln_modulate_bf16,
            gate_residual_bf16,
            rmsnorm_bf16,
            rope_3d_bf16,
            sdpa_bf16,
            sdpa_fa2_bf16,
            gelu_tanh_bf16,
            gated_gelu_bf16,
            add_bf16,
            vae_rmsnorm_f32,
            vae_silu_f32,
            vae_add_f32,
            vae_upsample2d_f32,
            vae_conv3d_causal_f32,
            im2col_3d_bf16,
            im2col_3d_vec8_bf16,
            upsample_2x_nhwc_bf16,
            time_unshuffle_2x_nhwc_bf16,
            vae_attn_bf16,
            #[cfg(feature = "cuda")]
            vae_attn_fa2_bf16,
            copy_u16,
            #[cfg(feature = "cuda")]
            fp8_add_bf16_inplace,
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

    /// Encodes `wan_layernorm_bf16` over `[rows, d_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: Option<&SharedBuffer>,
        bias: Option<&SharedBuffer>,
        out: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(d_dim)
            .map_err(|_| WanError::InvalidInput("d_dim overflows u32".to_owned()))?;
        let (w_buf, b_buf, has_affine) = match (weight, bias) {
            (Some(w), Some(b)) => (w, b, 1u32),
            _ => (&self.dummy_buf, &self.dummy_buf, 0u32),
        };
        batch.set_pipeline(&self.layernorm_bf16);
        batch.set_slice(0, x);
        batch.set_buffer(1, w_buf, 0);
        batch.set_buffer(2, b_buf, 0);
        batch.set_slice(3, out);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &eps);
        batch.set_bytes(6, &has_affine);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes fused AdaLN-Zero `LayerNorm(x) * (1 + scale) + shift` over `[rows, d_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(d_dim)
            .map_err(|_| WanError::InvalidInput("d_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.adaln_modulate_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, shift);
        batch.set_slice(2, scale);
        batch.set_slice(3, out);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes in-place gated residual `x += gate * h` over `[rows, d_dim]`.
    pub fn gate_residual_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        h: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
    ) -> Result<()> {
        let total = rows.saturating_mul(d_dim);
        if total == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(d_dim)
            .map_err(|_| WanError::InvalidInput("d_dim overflows u32".to_owned()))?;
        let t_u = u32::try_from(total)
            .map_err(|_| WanError::InvalidInput("total overflows u32".to_owned()))?;
        let vec_threads = total.div_ceil(4);
        batch.set_pipeline(&self.gate_residual_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, h);
        batch.set_slice(2, gate);
        batch.set_bytes(3, &d_u);
        batch.set_bytes(4, &t_u);
        batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        Ok(())
    }

    /// Encodes RMSNorm over `[rows, d_dim]` with BF16 weight `[d_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        out: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let d_u = u32::try_from(d_dim)
            .map_err(|_| WanError::InvalidInput("d_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.rmsnorm_bf16);
        batch.set_slice(0, x);
        batch.set_buffer(1, weight, 0);
        batch.set_slice(2, out);
        batch.set_bytes(3, &d_u);
        batch.set_bytes(4, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Applies 3D factorized RoPE in-place on `[seq_len, num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_3d_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cos_tbl: &SharedBuffer,
        sin_tbl: &SharedBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total_pairs = seq_len * num_heads * (head_dim / 2);
        if total_pairs == 0 {
            return Ok(());
        }
        let h_u = u32::try_from(num_heads)
            .map_err(|_| WanError::InvalidInput("num_heads overflows u32".to_owned()))?;
        let d_u = u32::try_from(head_dim)
            .map_err(|_| WanError::InvalidInput("head_dim overflows u32".to_owned()))?;
        let p_u = u32::try_from(total_pairs)
            .map_err(|_| WanError::InvalidInput("total_pairs overflows u32".to_owned()))?;
        batch.set_pipeline(&self.rope_3d_bf16);
        batch.set_slice(0, x);
        batch.set_buffer(1, cos_tbl, 0);
        batch.set_buffer(2, sin_tbl, 0);
        batch.set_bytes(3, &h_u);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &p_u);
        batch.dispatch_threads((total_pairs, 1, 1), (256.min(total_pairs), 1, 1));
        Ok(())
    }

    /// Encodes online-softmax SDPA for `[l_q, num_heads, head_dim]` × `[l_k, num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        key_mask: Option<&SharedBuffer>,
        rel_bias: Option<&SharedBuffer>,
        out: BufferSlice<'_>,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if l_q == 0 || l_k == 0 || num_heads == 0 {
            return Ok(());
        }
        if head_dim > 128 {
            return Err(WanError::InvalidInput(format!(
                "wan_sdpa_bf16 supports head_dim <= 128, got {head_dim}"
            )));
        }
        let lq_u = u32::try_from(l_q)
            .map_err(|_| WanError::InvalidInput("l_q overflows u32".to_owned()))?;
        let lk_u = u32::try_from(l_k)
            .map_err(|_| WanError::InvalidInput("l_k overflows u32".to_owned()))?;
        let nh_u = u32::try_from(num_heads)
            .map_err(|_| WanError::InvalidInput("num_heads overflows u32".to_owned()))?;
        let hd_u = u32::try_from(head_dim)
            .map_err(|_| WanError::InvalidInput("head_dim overflows u32".to_owned()))?;

        // Fast FlashAttention-2 Tensor Core / simdgroup_matrix path for unmasked Wan DiT SDPA.
        #[cfg(feature = "cuda")]
        let head_dim_ok = head_dim == 64 || head_dim == 128;
        #[cfg(not(feature = "cuda"))]
        let head_dim_ok = head_dim.is_multiple_of(16) && (64..=128).contains(&head_dim);
        let use_fa2 = key_mask.is_none()
            && rel_bias.is_none()
            && head_dim_ok
            && (l_q >= 16 || l_k >= 32)
            && self.ops.supports_nax();
        if use_fa2 {
            #[cfg(feature = "cuda")]
            let bq = 64usize;
            #[cfg(not(feature = "cuda"))]
            let bq = 32usize;
            batch.set_pipeline(&self.sdpa_fa2_bf16);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &lq_u);
            batch.set_bytes(5, &lk_u);
            batch.set_bytes(6, &nh_u);
            batch.set_bytes(7, &hd_u);
            batch.set_bytes(8, &scale);
            batch.dispatch_threadgroups((num_heads, l_q.div_ceil(bq), 1), (128, 1, 1));
            return Ok(());
        }

        let (mask_buf, has_mask) = match key_mask {
            Some(m) => (m, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        let (rb_buf, has_rb) = match rel_bias {
            Some(r) => (r, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        batch.set_pipeline(&self.sdpa_bf16);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_buffer(3, mask_buf, 0);
        batch.set_buffer(4, rb_buf, 0);
        batch.set_slice(5, out);
        batch.set_bytes(6, &lq_u);
        batch.set_bytes(7, &lk_u);
        batch.set_bytes(8, &nh_u);
        batch.set_bytes(9, &hd_u);
        batch.set_bytes(10, &scale);
        batch.set_bytes(11, &has_mask);
        batch.set_bytes(12, &has_rb);
        batch.dispatch_threadgroups((num_heads, l_q.div_ceil(4), 1), (128, 1, 1));
        Ok(())
    }

    /// Encodes `GELU(approximate="tanh")` in BF16.
    pub fn gelu_tanh_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        let vec_threads = count.div_ceil(4);
        batch.set_pipeline(&self.gelu_tanh_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &c_u);
        batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        Ok(())
    }

    /// Encodes UMT5 gated GELU `GELU(tanh)(a) * b` in BF16.
    pub fn gated_gelu_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        let vec_threads = count.div_ceil(4);
        batch.set_pipeline(&self.gated_gelu_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, out);
        batch.set_bytes(3, &c_u);
        batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        Ok(())
    }

    /// Encodes elementwise `dst = a + b` in BF16.
    pub fn add_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        let vec_threads = count.div_ceil(4);
        batch.set_pipeline(&self.add_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &c_u);
        batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE Channel RMSNorm over `[channels, spatial_total]`.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_rmsnorm_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        gamma: &SharedBuffer,
        out: BufferSlice<'_>,
        channels: usize,
        spatial_total: usize,
        eps: f32,
    ) -> Result<()> {
        if channels == 0 || spatial_total == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(channels)
            .map_err(|_| WanError::InvalidInput("channels overflows u32".to_owned()))?;
        let s_u = u32::try_from(spatial_total)
            .map_err(|_| WanError::InvalidInput("spatial_total overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_rmsnorm_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, gamma, 0);
        batch.set_slice(2, out);
        batch.set_bytes(3, &c_u);
        batch.set_bytes(4, &s_u);
        batch.set_bytes(5, &eps);
        batch.dispatch_threadgroups((spatial_total, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE elementwise SiLU in FP32.
    pub fn vae_silu_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_silu_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &c_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE elementwise FP32 add `dst = a + b`.
    pub fn vae_add_f32(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(count)
            .map_err(|_| WanError::InvalidInput("count overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_add_f32);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &c_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE 2× spatial nearest-neighbor upsampling.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_upsample2d_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        channels: usize,
        t_dim: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<()> {
        let total = channels * t_dim * (h_in * 2) * (w_in * 2);
        if total == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(channels)
            .map_err(|_| WanError::InvalidInput("channels overflows u32".to_owned()))?;
        let t_u = u32::try_from(t_dim)
            .map_err(|_| WanError::InvalidInput("t_dim overflows u32".to_owned()))?;
        let h_u = u32::try_from(h_in)
            .map_err(|_| WanError::InvalidInput("h_in overflows u32".to_owned()))?;
        let w_u = u32::try_from(w_in)
            .map_err(|_| WanError::InvalidInput("w_in overflows u32".to_owned()))?;
        batch.set_pipeline(&self.vae_upsample2d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &c_u);
        batch.set_bytes(3, &t_u);
        batch.set_bytes(4, &h_u);
        batch.set_bytes(5, &w_u);
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        Ok(())
    }

    /// Encodes Wan 3D VAE causal 3D convolution in FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_conv3d_causal_f32(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<&SharedBuffer>,
        weight: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        out: BufferSlice<'_>,
        params: WanConv3dParams,
    ) -> Result<()> {
        let total = (params.c_out as usize)
            * (params.t_out as usize)
            * (params.h_out as usize)
            * (params.w_out as usize);
        if total == 0 {
            return Ok(());
        }
        let cache_buf = cache.unwrap_or(&self.dummy_buf);
        let bias_buf = bias.unwrap_or(&self.dummy_buf);
        batch.set_pipeline(&self.vae_conv3d_causal_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, cache_buf, 0);
        batch.set_buffer(2, weight, 0);
        batch.set_buffer(3, bias_buf, 0);
        batch.set_slice(4, out);
        batch.set_bytes(5, &params);
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        Ok(())
    }

    /// Encodes channel-last (`[T, H, W, C]` BF16) causal 3D im2col gather into `cols`.
    pub fn im2col_3d_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<&SharedBuffer>,
        cols: BufferSlice<'_>,
        params: WanIm2Col3dParams,
    ) -> Result<()> {
        let total = (params.strip_rows as usize)
            * (params.kt as usize)
            * (params.kh as usize)
            * (params.kw as usize)
            * (params.c_in as usize);
        if total == 0 {
            return Ok(());
        }
        let cache_buf = cache.unwrap_or(&self.dummy_buf);
        let use_vec8 = params.c_in.is_multiple_of(8)
            && x.offset().is_multiple_of(16)
            && cols.offset().is_multiple_of(16);
        if use_vec8 {
            let total8 = total / 8;
            batch.set_pipeline(&self.im2col_3d_vec8_bf16);
            batch.set_slice(0, x);
            batch.set_buffer(1, cache_buf, 0);
            batch.set_slice(2, cols);
            batch.set_bytes(3, &params);
            batch.dispatch_threads((total8, 1, 1), (256.min(total8), 1, 1));
        } else {
            batch.set_pipeline(&self.im2col_3d_bf16);
            batch.set_slice(0, x);
            batch.set_buffer(1, cache_buf, 0);
            batch.set_slice(2, cols);
            batch.set_bytes(3, &params);
            batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        }
        Ok(())
    }

    /// Encodes nearest-neighbor 2× spatial upsampling in channel-last `[T, H, W, C]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_2x_nhwc_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        t_dim: usize,
        h_in: usize,
        w_in: usize,
        c_dim: usize,
    ) -> Result<()> {
        let total = t_dim * (h_in * 2) * (w_in * 2) * c_dim;
        if total == 0 {
            return Ok(());
        }
        let t_u = u32::try_from(t_dim)
            .map_err(|_| WanError::InvalidInput("t_dim overflows u32".to_owned()))?;
        let h_u = u32::try_from(h_in)
            .map_err(|_| WanError::InvalidInput("h_in overflows u32".to_owned()))?;
        let w_u = u32::try_from(w_in)
            .map_err(|_| WanError::InvalidInput("w_in overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_dim)
            .map_err(|_| WanError::InvalidInput("c_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.upsample_2x_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &t_u);
        batch.set_bytes(3, &h_u);
        batch.set_bytes(4, &w_u);
        batch.set_bytes(5, &c_u);
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        Ok(())
    }

    /// Encodes temporal 2× unshuffle `[T, H, W, 2*C] -> [2*T, H, W, C]` in BF16.
    pub fn time_unshuffle_2x_nhwc_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        t_in: usize,
        hw: usize,
        c_dim: usize,
    ) -> Result<()> {
        let total = t_in * 2 * hw * c_dim;
        if total == 0 {
            return Ok(());
        }
        let t_u = u32::try_from(t_in)
            .map_err(|_| WanError::InvalidInput("t_in overflows u32".to_owned()))?;
        let hw_u =
            u32::try_from(hw).map_err(|_| WanError::InvalidInput("hw overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_dim)
            .map_err(|_| WanError::InvalidInput("c_dim overflows u32".to_owned()))?;
        batch.set_pipeline(&self.time_unshuffle_2x_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &t_u);
        batch.set_bytes(3, &hw_u);
        batch.set_bytes(4, &c_u);
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1));
        Ok(())
    }

    /// Encodes single-head spatial self-attention for Wan 3D VAE middle block (`c <= 1024`).
    pub fn vae_attn_bf16(
        &self,
        batch: &ScopedBatch,
        qkv: BufferSlice<'_>,
        out: BufferSlice<'_>,
        hw: usize,
        c_dim: usize,
    ) -> Result<()> {
        if hw == 0 || c_dim == 0 {
            return Ok(());
        }
        if c_dim > 1024 {
            return Err(WanError::InvalidInput(format!(
                "wan_vae_attn_bf16 supports c_dim <= 1024, got {c_dim}"
            )));
        }
        let hw_u =
            u32::try_from(hw).map_err(|_| WanError::InvalidInput("hw overflows u32".to_owned()))?;
        let c_u = u32::try_from(c_dim)
            .map_err(|_| WanError::InvalidInput("c_dim overflows u32".to_owned()))?;
        let scale = (c_dim as f32).sqrt().recip();
        #[cfg(feature = "cuda")]
        if c_dim.is_multiple_of(128) && hw >= 64 && self.ops.supports_nax() {
            batch.set_pipeline(&self.vae_attn_fa2_bf16);
            batch.set_slice(0, qkv);
            batch.set_slice(1, out);
            batch.set_bytes(2, &hw_u);
            batch.set_bytes(3, &c_u);
            batch.set_bytes(4, &scale);
            batch.dispatch_threadgroups((hw.div_ceil(64), c_dim / 128, 1), (128, 1, 1));
            return Ok(());
        }
        batch.set_pipeline(&self.vae_attn_bf16);
        batch.set_slice(0, qkv);
        batch.set_slice(1, out);
        batch.set_bytes(2, &hw_u);
        batch.set_bytes(3, &c_u);
        batch.set_bytes(4, &scale);
        batch.dispatch_threadgroups((hw.div_ceil(4), 1, 1), (128, 1, 1));
        Ok(())
    }

    /// Encodes a device-to-device copy of `count` 16-bit elements (`count * 2` bytes) from `src`
    /// to `dst` using 128-bit vectorized loads/stores when 16-byte aligned.
    ///
    /// # Errors
    /// Returns [`WanError::InvalidInput`] if `count` overflows `u64`.
    pub fn copy_u16(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let count_u = u64::try_from(count)
            .map_err(|_| WanError::InvalidInput("copy_u16 count overflows u64".to_owned()))?;
        let vec8_threads = count.div_ceil(8);
        batch.set_pipeline(&self.copy_u16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &count_u);
        batch.dispatch_threads((vec8_threads, 1, 1), (256.min(vec8_threads), 1, 1));
        Ok(())
    }

    /// Merges a distilled LoRA adapter (`up @ down * scale * strength`) into an `F8E4M3` linear
    /// weight entirely on GPU (`linear_bf16` Tensor Core GEMM + fused FP8 add + multi-block
    /// dynamic FP8 requantization), returning `(weight_fp8_buf, scale_f32_buf)` on GPU without
    /// round-tripping through CPU memory.
    ///
    /// Cuts 14B expert LoRA merge time on A100/G4 from ~350–1500s on CPU to <1s on GPU!
    ///
    /// # Errors
    /// Returns [`WanError`] on GPU execution or allocation failure.
    #[cfg(feature = "cuda")]
    pub fn merge_lora_into_fp8_gpu(
        &self,
        raw_fp8: &[u8],
        base_scale: f32,
        lora: &WanLoraSet,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<(SharedBuffer, SharedBuffer)>> {
        let mut scratch = LoraMergeScratch::default();
        self.merge_lora_into_fp8_gpu_with_scratch(
            raw_fp8,
            base_scale,
            lora,
            prefix,
            out_features,
            in_features,
            &mut scratch,
            true,
        )
    }

    /// Same as [`Self::merge_lora_into_fp8_gpu`], reusing GPU scratch allocations inside `scratch`
    /// across all linear layers in an expert. When `sync == false`, work is submitted
    /// asynchronously on the active CUDA stream with zero host stalls; the caller must call
    /// `scratch.finish(gpu)` once all layers are queued.
    ///
    /// # Errors
    /// Returns [`WanError`] on GPU execution or allocation failure.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn merge_lora_into_fp8_gpu_with_scratch(
        &self,
        raw_fp8: &[u8],
        base_scale: f32,
        lora: &WanLoraSet,
        prefix: &str,
        out_features: usize,
        in_features: usize,
        scratch: &mut LoraMergeScratch,
        sync: bool,
    ) -> Result<Option<(SharedBuffer, SharedBuffer)>> {
        let Some(delta) = lora.get(prefix) else {
            return Ok(None);
        };
        if delta.out_features != out_features
            || delta.in_features != in_features
            || raw_fp8.len() != out_features * in_features
        {
            return Ok(None);
        }
        let coeff = delta.scale * lora.strength();
        if coeff == 0.0 {
            return Ok(None);
        }
        let r = delta.rank;

        scratch.up_bf16.clear();
        scratch.up_bf16.reserve(out_features * r);
        for &v in &delta.up {
            scratch.up_bf16.push(bf16::from_f32(v * coeff).to_bits());
        }
        scratch.down_t_bf16.resize(in_features * r, 0u16);
        for k in 0..r {
            let src_row = &delta.down[k * in_features..(k + 1) * in_features];
            for i in 0..in_features {
                scratch.down_t_bf16[i * r + k] = bf16::from_f32(src_row[i]).to_bits();
            }
        }

        let up_bf16 = std::mem::take(&mut scratch.up_bf16);
        let down_t_bf16 = std::mem::take(&mut scratch.down_t_bf16);
        let res = self.merge_lora_into_fp8_prepped(
            raw_fp8,
            base_scale,
            &up_bf16,
            &down_t_bf16,
            out_features,
            in_features,
            r,
            scratch,
            sync,
        );
        scratch.up_bf16 = up_bf16;
        scratch.down_t_bf16 = down_t_bf16;
        Ok(Some(res?))
    }

    /// Streams an async GPU LoRA merge using pre-converted BF16 `up_bf16` (`[out, r]`) and
    /// `down_t_bf16` (`[in, r]`) factor slices prepared by parallel CPU reader threads.
    ///
    /// # Errors
    /// Returns [`WanError`] on GPU allocation or execution failure.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn merge_lora_into_fp8_prepped(
        &self,
        raw_fp8: &[u8],
        base_scale: f32,
        up_bf16: &[u16],
        down_t_bf16: &[u16],
        out_features: usize,
        in_features: usize,
        rank: usize,
        scratch: &mut LoraMergeScratch,
        sync: bool,
    ) -> Result<(SharedBuffer, SharedBuffer)> {
        let total = out_features * in_features;
        let up_bytes = up_bf16.len() * 2;
        let down_bytes = down_t_bf16.len() * 2;
        let delta_bytes = total * 2;
        scratch.ensure_capacity(self, up_bytes, down_bytes, delta_bytes)?;

        let up_buf = scratch
            .up_buf
            .as_mut()
            .ok_or_else(|| WanError::InvalidInput("missing up_buf scratch".to_owned()))?;
        self.write_device_slice(up_buf, up_bf16)?;
        let down_t_buf = scratch
            .down_t_buf
            .as_mut()
            .ok_or_else(|| WanError::InvalidInput("missing down_t_buf scratch".to_owned()))?;
        self.write_device_slice(down_t_buf, down_t_bf16)?;

        let up_buf = scratch
            .up_buf
            .as_ref()
            .ok_or_else(|| WanError::InvalidInput("missing up_buf scratch".to_owned()))?;
        let down_t_buf = scratch
            .down_t_buf
            .as_ref()
            .ok_or_else(|| WanError::InvalidInput("missing down_t_buf scratch".to_owned()))?;
        let delta_bf16_buf = scratch
            .delta_bf16_buf
            .as_ref()
            .ok_or_else(|| WanError::InvalidInput("missing delta_bf16_buf scratch".to_owned()))?;
        let scale_scratch = scratch
            .scale_scratch
            .as_ref()
            .ok_or_else(|| WanError::InvalidInput("missing scale_scratch".to_owned()))?;

        let w_fp8_buf = self.buffer_from_slice(raw_fp8)?;
        let scales_buf = self.alloc_buffer(16)?;

        let count_u = u32::try_from(total)
            .map_err(|_| WanError::InvalidInput("LoRA weight count overflows u32".to_owned()))?;
        let vec8_threads = total.div_ceil(8);

        let batch = self.begin_batch()?;
        // 1. delta_bf16[out, in] = (coeff * up[out, r]) @ down_t[in, r]^T
        self.ops.linear_bf16(
            &batch,
            up_buf.subslice(0, up_bytes)?,
            down_t_buf,
            None,
            delta_bf16_buf.subslice(0, delta_bytes)?,
            out_features,
            rank,
            in_features,
            true,
        )?;
        // 2. delta_bf16[i] += fp8(w_fp8[i]) * base_scale
        batch.set_pipeline(&self.fp8_add_bf16_inplace);
        batch.set_slice(0, w_fp8_buf.as_slice());
        batch.set_slice(1, delta_bf16_buf.subslice(0, delta_bytes)?);
        batch.set_bytes(2, &base_scale);
        batch.set_bytes(3, &count_u);
        batch.dispatch_threads((vec8_threads, 1, 1), (256.min(vec8_threads), 1, 1));
        // 3. Re-quantize merged BF16 -> FP8 E4M3 back into `w_fp8_buf` + `scale_scratch[0]`
        self.ops.bf16_quant_to_fp8_dynamic(
            &batch,
            delta_bf16_buf.subslice(0, delta_bytes)?,
            scale_scratch.as_slice(),
            w_fp8_buf.as_slice(),
            total,
        )?;
        // 4. Copy the 4-byte `f32` scale on GPU (`count = 2` u16 elements) -> zero host readback!
        self.copy_u16(
            &batch,
            scale_scratch.subslice(0, 4)?,
            scales_buf.subslice(0, 4)?,
            2,
        )?;
        if sync {
            batch.commit_and_wait()?;
            scratch.retired.clear();
        } else {
            let _ = batch.commit_async();
        }

        Ok((w_fp8_buf, scales_buf))
    }
}

/// Reusable scratch buffers for amortizing async GPU LoRA merging across all linear layers.
#[derive(Debug, Default)]
pub struct LoraMergeScratch {
    #[cfg(feature = "cuda")]
    up_bf16: Vec<u16>,
    #[cfg(feature = "cuda")]
    down_t_bf16: Vec<u16>,
    #[cfg(feature = "cuda")]
    up_buf: Option<SharedBuffer>,
    #[cfg(feature = "cuda")]
    down_t_buf: Option<SharedBuffer>,
    #[cfg(feature = "cuda")]
    delta_bf16_buf: Option<SharedBuffer>,
    #[cfg(feature = "cuda")]
    scale_scratch: Option<SharedBuffer>,
    #[cfg(feature = "cuda")]
    retired: Vec<SharedBuffer>,
}

impl LoraMergeScratch {
    /// Waits for all asynchronously queued LoRA merge kernels on `gpu` to finish and drops any
    /// retired scratch buffers.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on GPU sync failure.
    pub fn finish(&mut self, gpu: &WanGpu) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            gpu.sync()?;
            self.retired.clear();
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = gpu;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn ensure_capacity(
        &mut self,
        gpu: &WanGpu,
        up_bytes: usize,
        down_bytes: usize,
        delta_bytes: usize,
    ) -> Result<()> {
        if self.up_buf.as_ref().is_none_or(|b| b.byte_len() < up_bytes)
            && let Some(old) = self.up_buf.replace(gpu.alloc_buffer(up_bytes.max(16))?)
        {
            self.retired.push(old);
        }
        if self
            .down_t_buf
            .as_ref()
            .is_none_or(|b| b.byte_len() < down_bytes)
            && let Some(old) = self
                .down_t_buf
                .replace(gpu.alloc_buffer(down_bytes.max(16))?)
        {
            self.retired.push(old);
        }
        if self
            .delta_bf16_buf
            .as_ref()
            .is_none_or(|b| b.byte_len() < delta_bytes)
            && let Some(old) = self
                .delta_bf16_buf
                .replace(gpu.alloc_buffer(delta_bytes.max(16))?)
        {
            self.retired.push(old);
        }
        if self.scale_scratch.is_none() {
            self.scale_scratch = Some(gpu.alloc_buffer(2048)?);
        }
        Ok(())
    }
}

/// CPU-preloaded raw linear layer ready for zero-stall async GPU upload + optional LoRA merge.
/// Produced concurrently by multi-threaded `pread` workers and consumed on the GPU thread.
#[derive(Debug)]
pub enum PreloadedLinear {
    /// Dense BF16 weight + optional BF16 bias (with any LoRA already merged on CPU).
    Bf16 {
        /// Weight BF16 bits `[out_features, in_features]`.
        weight_bf16: Vec<u16>,
        /// Optional bias BF16 bits `[out_features]`.
        bias_bf16: Option<Vec<u16>>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
    /// Native FP8 E4M3 weight + scale + optional pre-converted GPU LoRA factors `(up, down_t, r)`.
    Fp8 {
        /// Raw FP8 E4M3 bytes `[out_features, in_features]`.
        raw_fp8: Vec<u8>,
        /// Scale values (`[1]` for per-tensor, `[out_features]` for per-channel).
        scale_vals: Vec<f32>,
        /// Whether `scale_vals` is per-channel.
        per_channel: bool,
        /// Optional bias BF16 bits `[out_features]`.
        bias_bf16: Option<Vec<u16>>,
        /// Pre-converted GPU LoRA `(up_bf16, down_t_bf16, rank)` ready for async CUDA merge.
        #[cfg(feature = "cuda")]
        gpu_lora: Option<(Vec<u16>, Vec<u16>, usize)>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
}

impl PreloadedLinear {
    /// Reads a linear layer's weight/bias/scale from `repo` using thread-safe `pread` and prepares
    /// LoRA factors on CPU (zero GPU calls — safe to execute in parallel across reader threads!).
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] if tensors are missing or malformed.
    pub fn read_from_repo(
        repo: &SafetensorsRepo,
        prefix: &str,
        lora: Option<&WanLoraSet>,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let meta = repo
            .meta(&w_key)
            .ok_or_else(|| WanError::Weight(format!("missing linear weight '{w_key}'")))?;
        if meta.shape.len() != 2 {
            return Err(WanError::Weight(format!(
                "expected 2D weight for '{w_key}', got {:?}",
                meta.shape
            )));
        }
        let out_features = meta.shape[0];
        let in_features = meta.shape[1];

        let bias_key = format!("{prefix}.bias");
        let bias_bf16 = if repo.contains(&bias_key) {
            let b_f32 = repo.load_f32_vec(&bias_key)?;
            Some(
                b_f32
                    .into_iter()
                    .map(|v| bf16::from_f32(v).to_bits())
                    .collect(),
            )
        } else {
            None
        };

        if meta.dtype == StDtype::F8_E4M3 {
            let scale_key = [
                format!("{prefix}.scale_weight"),
                format!("{prefix}.weight_scale"),
            ]
            .into_iter()
            .find(|k| repo.contains(k));

            let scale_vals = match scale_key {
                Some(ref sk) => repo.load_f32_vec(sk)?,
                None => vec![1.0_f32],
            };
            let per_channel = scale_vals.len() == out_features && scale_vals.len() > 1;
            let (_, mut raw_fp8) = repo.read_vec(&w_key)?;

            #[cfg(feature = "cuda")]
            let mut gpu_lora = None;
            #[cfg(not(feature = "cuda"))]
            let mut scale_vals = scale_vals;

            if !per_channel && let Some(lora_set) = lora {
                #[cfg(feature = "cuda")]
                if let Some(delta) = lora_set.get(prefix)
                    && delta.out_features == out_features
                    && delta.in_features == in_features
                    && raw_fp8.len() == out_features * in_features
                {
                    let coeff = delta.scale * lora_set.strength();
                    if coeff != 0.0 {
                        let r = delta.rank;
                        let mut up_bf16 = Vec::with_capacity(out_features * r);
                        for &v in &delta.up {
                            up_bf16.push(bf16::from_f32(v * coeff).to_bits());
                        }
                        let mut down_t_bf16 = vec![0u16; in_features * r];
                        for k in 0..r {
                            let src_row = &delta.down[k * in_features..(k + 1) * in_features];
                            for i in 0..in_features {
                                down_t_bf16[i * r + k] = bf16::from_f32(src_row[i]).to_bits();
                            }
                        }
                        gpu_lora = Some((up_bf16, down_t_bf16, r));
                    }
                }
                #[cfg(not(feature = "cuda"))]
                if let Some((merged_fp8, new_scale)) = lora_set.merge_into_fp8(
                    prefix,
                    &raw_fp8,
                    scale_vals[0],
                    out_features,
                    in_features,
                ) {
                    raw_fp8 = merged_fp8;
                    scale_vals = vec![new_scale];
                }
            }
            let _ = &mut raw_fp8;
            return Ok(Self::Fp8 {
                raw_fp8,
                scale_vals,
                per_channel,
                bias_bf16,
                #[cfg(feature = "cuda")]
                gpu_lora,
                out_features,
                in_features,
            });
        }

        let mut weight_bf16: Vec<u16> = match meta.dtype {
            StDtype::BF16 => {
                let (_, raw) = repo.read_vec(&w_key)?;
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_le_bytes(c))
                    .collect()
            }
            _ => {
                let vals = repo.load_f32_vec(&w_key)?;
                vals.into_iter()
                    .map(|v| bf16::from_f32(v).to_bits())
                    .collect()
            }
        };
        if let Some(lora_set) = lora {
            lora_set.merge_into_bf16(prefix, &mut weight_bf16, out_features, in_features);
        }
        Ok(Self::Bf16 {
            weight_bf16,
            bias_bf16,
            out_features,
            in_features,
        })
    }

    /// Uploads this preloaded linear layer onto `gpu` using stream-ordered async DMA and queues
    /// any CUDA LoRA merge asynchronously on `lora_scratch` (zero host sync!).
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on GPU allocation, upload, or kernel failure.
    pub fn upload_async(
        self,
        gpu: &WanGpu,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        lora_scratch: &mut LoraMergeScratch,
    ) -> Result<WanLinear> {
        match self {
            Self::Bf16 {
                weight_bf16,
                bias_bf16,
                out_features,
                in_features,
            } => {
                let weight = gpu.buffer_from_slice(&weight_bf16)?;
                let bias = match bias_bf16 {
                    Some(b) => Some(gpu.buffer_from_slice(&b)?),
                    None => None,
                };
                Ok(WanLinear::Bf16 {
                    weight,
                    bias,
                    out_features,
                    in_features,
                })
            }
            Self::Fp8 {
                raw_fp8,
                scale_vals,
                per_channel,
                bias_bf16,
                #[cfg(feature = "cuda")]
                gpu_lora,
                out_features,
                in_features,
            } => {
                let bias = match bias_bf16 {
                    Some(b) => Some(gpu.buffer_from_slice(&b)?),
                    None => None,
                };
                #[cfg(feature = "cuda")]
                if let Some((up_bf16, down_t_bf16, rank)) = gpu_lora {
                    let (weight, scales) = gpu.merge_lora_into_fp8_prepped(
                        &raw_fp8,
                        scale_vals[0],
                        &up_bf16,
                        &down_t_bf16,
                        out_features,
                        in_features,
                        rank,
                        lora_scratch,
                        false,
                    )?;
                    return Ok(WanLinear::Fp8 {
                        weight,
                        scales,
                        per_channel: false,
                        bias,
                        out_features,
                        in_features,
                    });
                }
                let weight = gpu.buffer_from_slice(&raw_fp8)?;
                let scales = gpu.buffer_from_slice(&scale_vals)?;
                Ok(WanLinear::Fp8 {
                    weight,
                    scales,
                    per_channel,
                    bias,
                    out_features,
                    in_features,
                })
            }
        }
    }
}

/// Linear projection weight stored natively on GPU as either `F8E4M3` (1 byte/elem + `f32` scale)
/// or dense `BF16` (2 bytes/elem), executing seamlessly on both Metal and CUDA.
#[derive(Debug)]
pub enum WanLinear {
    /// Dense BF16 linear projection (`[out_features, in_features]`).
    Bf16 {
        /// Weight matrix `[out_features, in_features]` in BF16.
        weight: SharedBuffer,
        /// Optional BF16 bias `[out_features]`.
        bias: Option<SharedBuffer>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
    /// Scaled OCP FP8 (`F8E4M3`) linear projection (`[out_features, in_features]`).
    Fp8 {
        /// Weight matrix `[out_features, in_features]` in `F8E4M3` (1 byte/elem).
        weight: SharedBuffer,
        /// Device `F32` scale buffer (`[1]` for per-tensor, `[out_features]` for per-channel).
        scales: SharedBuffer,
        /// Whether `scales` is per-channel (`true`) or per-tensor (`false`).
        per_channel: bool,
        /// Optional BF16 bias `[out_features]`.
        bias: Option<SharedBuffer>,
        /// Output dimension (`N`).
        out_features: usize,
        /// Input dimension (`K`).
        in_features: usize,
    },
}

impl WanLinear {
    /// Loads a linear layer (`<prefix>.weight` + optional `<prefix>.bias` + optional
    /// `<prefix>.scale_weight` / `<prefix>.weight_scale`) from a safetensors repository, merging
    /// any matching LoRA delta from `lora` at load time.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] if the weight tensor is missing or malformed.
    pub fn load(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        prefix: &str,
        lora: Option<&WanLoraSet>,
    ) -> Result<Self> {
        let mut scratch = LoraMergeScratch::default();
        let layer = Self::load_with_scratch(gpu, repo, prefix, lora, &mut scratch)?;
        scratch.finish(gpu)?;
        Ok(layer)
    }

    /// Loads a linear layer reusing GPU LoRA merge scratch buffers across layers.
    /// Callers must invoke `lora_scratch.finish(gpu)` once all layers have been queued.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] if the weight tensor is missing or malformed.
    pub fn load_with_scratch(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        prefix: &str,
        lora: Option<&WanLoraSet>,
        lora_scratch: &mut LoraMergeScratch,
    ) -> Result<Self> {
        PreloadedLinear::read_from_repo(repo, prefix, lora)?.upload_async(gpu, lora_scratch)
    }

    /// Creates a synthetic FP8 linear layer directly from `f32` weights (useful for conformance &
    /// unit tests).
    ///
    /// # Errors
    /// Returns [`WanError`] on invalid shape or GPU allocation failure.
    pub fn from_f32_as_fp8(
        gpu: &WanGpu,
        weights_f32: &[f32],
        bias_f32: Option<&[f32]>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        if weights_f32.len() != out_features * in_features {
            return Err(WanError::InvalidInput(
                "weight length mismatch in from_f32_as_fp8".to_owned(),
            ));
        }
        let (fp8_bytes, scale) = quantize_f32_to_f8e4m3_per_tensor(weights_f32);
        let weight = gpu.buffer_from_slice(&fp8_bytes)?;
        let scales = gpu.buffer_from_slice(&[scale])?;
        let bias = match bias_f32 {
            Some(b) => Some(gpu.buffer_from_f32_as_bf16(b)?),
            None => None,
        };
        Ok(Self::Fp8 {
            weight,
            scales,
            per_channel: false,
            bias,
            out_features,
            in_features,
        })
    }

    /// Creates a synthetic BF16 linear layer directly from `f32` weights (useful for tests).
    ///
    /// # Errors
    /// Returns [`WanError`] on invalid shape or GPU allocation failure.
    pub fn from_f32_as_bf16(
        gpu: &WanGpu,
        weights_f32: &[f32],
        bias_f32: Option<&[f32]>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        if weights_f32.len() != out_features * in_features {
            return Err(WanError::InvalidInput(
                "weight length mismatch in from_f32_as_bf16".to_owned(),
            ));
        }
        let weight = gpu.buffer_from_f32_as_bf16(weights_f32)?;
        let bias = match bias_f32 {
            Some(b) => Some(gpu.buffer_from_f32_as_bf16(b)?),
            None => None,
        };
        Ok(Self::Bf16 {
            weight,
            bias,
            out_features,
            in_features,
        })
    }

    /// Output dimension (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_features, .. } | Self::Fp8 { out_features, .. } => *out_features,
        }
    }

    /// Input dimension (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_features, .. } | Self::Fp8 { in_features, .. } => *in_features,
        }
    }

    /// Total GPU memory bytes held by this layer.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { weight, bias, .. } => {
                weight.byte_len() + bias.as_ref().map_or(0, SharedBuffer::byte_len)
            }
            Self::Fp8 {
                weight,
                scales,
                bias,
                ..
            } => {
                weight.byte_len()
                    + scales.byte_len()
                    + bias.as_ref().map_or(0, SharedBuffer::byte_len)
            }
        }
    }

    /// Encodes `y[m, N] = x[m, K] @ W[N, K]^T (+ bias[N])` inside `batch`.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on kernel or bounds failure.
    pub fn forward(
        &self,
        gpu: &WanGpu,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<()> {
        match self {
            Self::Bf16 {
                weight,
                bias,
                out_features,
                in_features,
            } => {
                gpu.ops().linear_bf16(
                    batch,
                    x,
                    weight,
                    bias.as_ref(),
                    y,
                    m,
                    *in_features,
                    *out_features,
                    true,
                )?;
            }
            Self::Fp8 {
                weight,
                scales,
                per_channel,
                bias,
                out_features,
                in_features,
            } => {
                gpu.ops().linear_fp8_bf16(
                    batch,
                    x,
                    weight,
                    scales,
                    bias.as_ref(),
                    y,
                    m,
                    *in_features,
                    *out_features,
                    *per_channel,
                )?;
            }
        }
        Ok(())
    }

    /// Executes `y[m, N] = x[m, K] @ W[N, K]^T (+ bias[N])` directly on the GPU, using native
    /// SM89+ `cublasLtMatmul` (`CUDA_R_8F_E4M3`) Tensor Cores on L40S / Ada / Hopper when
    /// available and eligible, and falling back to `ScopedBatch` CUDA kernels otherwise.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on GPU failure.
    #[cfg(feature = "cuda")]
    pub fn forward_fast_fp8_stream(
        &self,
        gpu: &WanGpu,
        x: &SharedBuffer,
        y: &SharedBuffer,
        x_fp8_scratch: &SharedBuffer,
        x_scale_scratch: &SharedBuffer,
        m: usize,
    ) -> Result<()> {
        match self {
            Self::Fp8 {
                weight,
                scales,
                per_channel: false,
                bias,
                out_features,
                in_features,
            } => {
                if gpu.has_native_fp8_tensor_cores()
                    && m >= 16
                    && in_features.is_multiple_of(16)
                    && out_features.is_multiple_of(16)
                    && x_fp8_scratch.byte_len() >= m * in_features
                {
                    let batch = gpu.begin_batch()?;
                    gpu.ops().bf16_quant_to_fp8_dynamic(
                        &batch,
                        x.as_slice(),
                        x_scale_scratch.as_slice(),
                        x_fp8_scratch.as_slice(),
                        m * in_features,
                    )?;
                    let _ = batch.commit_async();
                    let ran = gpu.shared_backend().try_cublaslt_fp8_gemm_bf16(
                        x_fp8_scratch.inner().view(),
                        weight.inner().view(),
                        x_scale_scratch.inner().view(),
                        scales.inner().view(),
                        bias.as_ref().map(|b| b.inner().view()),
                        y.inner().view(),
                        m,
                        *out_features,
                        *in_features,
                    )?;
                    if ran {
                        return Ok(());
                    }
                } else if gpu.try_sm80_fp8_via_cublaslt_bf16(
                    x,
                    weight,
                    scales,
                    bias.as_ref(),
                    y,
                    m,
                    *out_features,
                    *in_features,
                )? {
                    return Ok(());
                }
            }
            Self::Bf16 {
                weight,
                bias,
                out_features,
                in_features,
            } if m >= 64 && in_features.is_multiple_of(8) && out_features.is_multiple_of(8) => {
                let ran = gpu.shared_backend().try_cublaslt_bf16_gemm_bf16(
                    x.inner().view(),
                    weight.inner().view(),
                    bias.as_ref().map(|b| b.inner().view()),
                    y.inner().view(),
                    m,
                    *out_features,
                    *in_features,
                )?;
                if ran {
                    return Ok(());
                }
            }
            _ => {}
        }
        let batch = gpu.begin_batch()?;
        self.forward(gpu, &batch, x.as_slice(), y.as_slice(), m)?;
        let _ = batch.commit_async();
        Ok(())
    }

    /// Executes `y[m, N] = (x_fp8 * x_scale) @ W[N, K]^T (+ bias[N])` reusing an already-quantized
    /// FP8 activation buffer (`x_fp8_scratch`, `x_scale_scratch`) across sibling projections
    /// (`Q/K/V` or `cross K/V`). Falls back to `x_bf16` via `cublasLt` BF16 (SM80) or `ScopedBatch`
    /// when ineligible.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on GPU failure.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fast_fp8_prequantized(
        &self,
        gpu: &WanGpu,
        x_bf16: &SharedBuffer,
        x_fp8_scratch: &SharedBuffer,
        x_scale_scratch: &SharedBuffer,
        y: &SharedBuffer,
        m: usize,
    ) -> Result<()> {
        match self {
            Self::Fp8 {
                weight,
                scales,
                per_channel: false,
                bias,
                out_features,
                in_features,
            } => {
                if gpu.has_native_fp8_tensor_cores()
                    && m >= 16
                    && in_features.is_multiple_of(16)
                    && out_features.is_multiple_of(16)
                    && x_fp8_scratch.byte_len() >= m * in_features
                {
                    let ran = gpu.shared_backend().try_cublaslt_fp8_gemm_bf16(
                        x_fp8_scratch.inner().view(),
                        weight.inner().view(),
                        x_scale_scratch.inner().view(),
                        scales.inner().view(),
                        bias.as_ref().map(|b| b.inner().view()),
                        y.inner().view(),
                        m,
                        *out_features,
                        *in_features,
                    )?;
                    if ran {
                        return Ok(());
                    }
                } else if gpu.try_sm80_fp8_via_cublaslt_bf16(
                    x_bf16,
                    weight,
                    scales,
                    bias.as_ref(),
                    y,
                    m,
                    *out_features,
                    *in_features,
                )? {
                    return Ok(());
                }
            }
            Self::Bf16 {
                weight,
                bias,
                out_features,
                in_features,
            } if m >= 64 && in_features.is_multiple_of(8) && out_features.is_multiple_of(8) => {
                let ran = gpu.shared_backend().try_cublaslt_bf16_gemm_bf16(
                    x_bf16.inner().view(),
                    weight.inner().view(),
                    bias.as_ref().map(|b| b.inner().view()),
                    y.inner().view(),
                    m,
                    *out_features,
                    *in_features,
                )?;
                if ran {
                    return Ok(());
                }
            }
            _ => {}
        }
        let batch = gpu.begin_batch()?;
        self.forward(gpu, &batch, x_bf16.as_slice(), y.as_slice(), m)?;
        let _ = batch.commit_async();
        Ok(())
    }
}
