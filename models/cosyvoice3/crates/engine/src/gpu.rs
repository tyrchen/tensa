//! Backend-generic GPU runtime primitives for Fun-CosyVoice 3.0 on `tensa-core::Backend`,
//! `tensa-ops::SharedInferOps<B>`, and `tensa-ops::SharedAudioInferOps<B>` (`clade:DES-526`,
//! `clade:REV-64` Phase 6).
//!
//! Keeps dense BF16 weights and MLX-affine packed Q4/Q8 weights resident in GPU VRAM without host
//! dequantization, and exposes clean command-batch encoders for Apple Metal and NVIDIA CUDA with
//! `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::{any::Any, fmt, sync::Arc};

use half::bf16;
use tensa_core::{
    Backend, CommandList as _, DType, DeviceBuffer as _, DeviceKind, GemmDescriptor, GemmLayout,
    KernelEncoder, KernelLibrary as _, Placement,
};
use tensa_ops::{
    ActivationDType, AudioInferBiasActParams, AudioInferCausalConv1dParams, AudioInferGemmParams,
    InferQuantParams, SharedAudioInferOps, SharedInferOps,
};

use crate::{
    error::Result,
    hift::HiFtStreamState,
    lm::LmKvCache,
    weights::{QuantizedMatrix, RawLinear},
};

/// Opaque device-resident KV cache handle owned by [`LmKvCache`] (isolated per synthesis session).
pub trait GpuKvState: Send + Sync + fmt::Debug {
    /// Clears cached sequence position without reallocating device buffers.
    fn reset(&mut self);
    /// Downcasts mutably for backend-specific KV dispatch.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Backend-erased GPU execution engine attached to [`crate::CosyVoice3Engine`].
///
/// Implemented generically for every [`tensa_core::Backend`] (Apple Metal & NVIDIA CUDA) by
/// `CosyGpuAccelerator<B>`.
pub trait GpuEngineOps: Send + Sync + fmt::Debug {
    /// Human-readable backend label (`"metal"` or `"cuda"`).
    fn backend_name(&self) -> &'static str;

    /// Current live GPU bytes allocated on the underlying backend.
    fn residency_bytes(&self) -> u64;

    /// Runs Qwen2.5-0.5B prefill/decode over `embeds` (`[M, hidden]`) on GPU and returns the final
    /// token's hidden state `[hidden]` and speech logits `[speech_vocab + ext]`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on backend dispatch or dimension failure.
    fn lm_forward_and_logits(
        &self,
        kv: &mut LmKvCache,
        embeds: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)>;

    /// Projects a hidden state `[hidden]` through the GPU-resident `llm_decoder` head.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on backend dispatch failure.
    fn lm_project_logits(&self, hidden: &[f32]) -> Result<Vec<f32>>;

    /// Runs `CausalMaskedDiffWithDiT` (`PreLookahead` + 22L DiT + cosine Euler ODE CFG) on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on validation or GPU dispatch failure.
    #[allow(clippy::too_many_arguments)]
    fn flow_infer_mel(
        &self,
        tokens: &[u32],
        prompt_tokens: &[u32],
        prompt_mel: &[f32],
        prompt_mel_frames: usize,
        speaker_emb: &[f32],
        streaming: bool,
        finalize: bool,
    ) -> Result<(Vec<f32>, usize)>;

    /// Runs `CausalHiFTGenerator` (`FP64 F0` + GPU `SineGen2` + GPU `CausalConv1d` upsample/MRF +
    /// iSTFT) with persistent streaming phase, PRNG, and causal conv states.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on validation or GPU dispatch failure.
    fn hift_synthesize(
        &self,
        mel: &[f32],
        n_frames: usize,
        finalize: bool,
        stream_state: Option<&mut HiFtStreamState>,
    ) -> Result<Vec<f32>>;
}

/// Shared GPU context holding `Arc<B>`, pre-compiled `SharedInferOps<B>` (BF16),
/// `SharedAudioInferOps<B>` (BF16), and hardware matrix-unit BF16 GEMM/GEMV pipelines.
pub struct CosyGpuRuntime<B: Backend> {
    backend: Arc<B>,
    infer: SharedInferOps<B>,
    audio: SharedAudioInferOps<B>,
    bf16_gemv_nt: B::Kernel,
    bf16_gemm_nt: B::Kernel,
    bf16_gemm_nt_nax: Option<B::Kernel>,
    bf16_gemm_nt_nax_bm64: Option<B::Kernel>,
    is_cuda: bool,
    zero_buf: B::Buffer,
    backend_name: &'static str,
}

impl<B: Backend> fmt::Debug for CosyGpuRuntime<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CosyGpuRuntime")
            .field("backend_name", &self.backend_name)
            .field("allocated_bytes", &self.backend.current_allocated_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CosyGpuRuntime<B> {
    /// Initializes a BF16 GPU runtime from any [`Backend`] and pre-loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] if kernel resolution or dummy buffer allocation fails.
    pub fn from_backend_and_lib(
        backend: Arc<B>,
        lib: &B::Library,
        backend_name: &'static str,
    ) -> Result<Self> {
        let infer = SharedInferOps::from_library(lib, ActivationDType::Bf16)?;
        let audio = SharedAudioInferOps::from_library(lib, ActivationDType::Bf16)?;
        let caps = backend.caps();
        let is_cuda = caps.kind == DeviceKind::Cuda;
        let use_nax = caps.has_matrix_units
            && (!is_cuda || caps.compute_capability.is_some_and(|(maj, _)| maj >= 8));
        let bf16_gemv_nt = lib.kernel("bf16_gemv")?;
        let bf16_gemm_nt = lib.kernel("bf16_gemm")?;
        let bf16_gemm_nt_nax = use_nax.then(|| lib.kernel("bf16_gemm_nax").ok()).flatten();
        let bf16_gemm_nt_nax_bm64 = use_nax
            .then(|| lib.kernel("bf16_gemm_nax_bm64").ok())
            .flatten();
        let zero_buf = backend.device_buffer_from_slice(&[0u8; 64])?;
        Ok(Self {
            backend,
            infer,
            audio,
            bf16_gemv_nt,
            bf16_gemm_nt,
            bf16_gemm_nt_nax,
            bf16_gemm_nt_nax_bm64,
            is_cuda,
            zero_buf,
            backend_name,
        })
    }

    /// Dispatches dense BF16 `out[M, N] = x[M, K] @ w[N, K]^T + bias` using hardware matrix units
    /// (Metal 4 NAX / Metal 3 `simdgroup_matrix` / NVIDIA cuBLASLt Tensor Cores).
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn encode_bf16_gemm_nt<'a, E: KernelEncoder<B>>(
        &'a self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: Option<B::View<'a>>,
        out: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if self.is_cuda
            && enc.try_encode_gemm(
                B::reborrow(x),
                B::reborrow(w),
                bias.map(B::reborrow),
                B::reborrow(out),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )?
        {
            return Ok(());
        }
        let has_bias: u32 = u32::from(bias.is_some());
        let bias_view = bias.unwrap_or_else(|| self.zero_view());
        let k_u32 = k as u32;
        let n_u32 = n as u32;
        if m == 1 {
            enc.set_kernel(&self.bf16_gemv_nt)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &k_u32)?;
            enc.set_bytes(5, &n_u32)?;
            enc.set_bytes(6, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))?;
            return Ok(());
        }
        let m_u32 = m as u32;
        if !self.is_cuda
            && m >= 64
            && let Some(nax64) = &self.bf16_gemm_nt_nax_bm64
        {
            enc.set_kernel(nax64)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &m_u32)?;
            enc.set_bytes(5, &k_u32)?;
            enc.set_bytes(6, &n_u32)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
            return Ok(());
        }
        if let Some(nax) = &self.bf16_gemm_nt_nax {
            let (gn, gm, tg) = if self.is_cuda {
                (n.div_ceil(128), m.div_ceil(128), 256)
            } else {
                (n.div_ceil(64), m.div_ceil(32), 128)
            };
            enc.set_kernel(nax)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &m_u32)?;
            enc.set_bytes(5, &k_u32)?;
            enc.set_bytes(6, &n_u32)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((gn, gm, 1), (tg, 1, 1))?;
            return Ok(());
        }
        let (gn, gm) = if self.is_cuda {
            (n.div_ceil(64), m.div_ceil(32))
        } else {
            (n.div_ceil(32), m.div_ceil(32))
        };
        enc.set_kernel(&self.bf16_gemm_nt)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias_view)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &m_u32)?;
        enc.set_bytes(5, &k_u32)?;
        enc.set_bytes(6, &n_u32)?;
        enc.set_bytes(7, &has_bias)?;
        enc.dispatch_threadgroups((gn, gm, 1), (128, 1, 1))?;
        Ok(())
    }

    /// Borrows the underlying backend handle.
    #[must_use]
    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    /// Borrows the pre-compiled BF16 [`SharedInferOps`].
    #[must_use]
    pub const fn infer(&self) -> &SharedInferOps<B> {
        &self.infer
    }

    /// Borrows the pre-compiled BF16 + FP32 [`SharedAudioInferOps`].
    #[must_use]
    pub const fn audio(&self) -> &SharedAudioInferOps<B> {
        &self.audio
    }

    /// Returns a reference to the backing zero buffer for residency registration.
    #[must_use]
    pub const fn zero_buffer(&self) -> &B::Buffer {
        &self.zero_buf
    }

    /// Returns a small zero-filled device view for unused optional kernel buffer slots.
    #[must_use]
    pub fn zero_view(&self) -> B::View<'_> {
        self.zero_buf.view()
    }

    /// Returns the backend label (`"metal"` or `"cuda"`).
    #[must_use]
    pub const fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    /// Current allocated GPU memory in bytes reported by the backend.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        self.backend.current_allocated_bytes() as u64
    }

    /// Uploads `f32` slice directly to a device buffer (`Placement::Device`).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on allocation or upload failure.
    pub fn upload_f32(&self, data: &[f32]) -> Result<B::Buffer> {
        let bytes = f32_slice_to_bytes(data);
        let payload = if bytes.is_empty() {
            &[0u8; 4][..]
        } else {
            &bytes
        };
        Ok(self.backend.device_buffer_from_slice(payload)?)
    }

    /// Uploads `f32` slice converted to BF16 (`2 B`/elem) into a device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on allocation or upload failure.
    pub fn upload_bf16_from_f32(&self, data: &[f32]) -> Result<B::Buffer> {
        let bytes = f32_slice_to_bf16_bytes(data);
        let payload = if bytes.is_empty() {
            &[0u8; 4][..]
        } else {
            &bytes
        };
        Ok(self.backend.device_buffer_from_slice(payload)?)
    }

    /// Uploads a `u32` slice directly into a device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on allocation or upload failure.
    pub fn upload_u32(&self, data: &[u32]) -> Result<B::Buffer> {
        let bytes = u32_slice_to_bytes(data);
        let payload = if bytes.is_empty() {
            &[0u8; 4][..]
        } else {
            &bytes
        };
        Ok(self.backend.device_buffer_from_slice(payload)?)
    }

    /// Allocates a host-readable FP32 buffer of `len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on allocation failure.
    pub fn alloc_host_f32(&self, len: usize) -> Result<B::Buffer> {
        let bytes = len.max(1).saturating_mul(4);
        Ok(self.backend.alloc_buffer(bytes, Placement::Host)?)
    }

    /// Allocates a host-readable BF16 buffer of `len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on allocation failure.
    pub fn alloc_host_bf16(&self, len: usize) -> Result<B::Buffer> {
        let bytes = len.max(1).saturating_mul(2);
        Ok(self.backend.alloc_buffer(bytes, Placement::Host)?)
    }

    /// Allocates a device-private BF16 buffer of `len` elements (e.g. KV pool / activations).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on allocation failure.
    pub fn alloc_device_bf16(&self, len: usize) -> Result<B::Buffer> {
        let bytes = len.max(1).saturating_mul(2);
        Ok(self.backend.alloc_buffer(bytes, Placement::Device)?)
    }

    /// Allocates a device-private FP32 buffer of `len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on allocation failure.
    pub fn alloc_device_f32(&self, len: usize) -> Result<B::Buffer> {
        let bytes = len.max(1).saturating_mul(4);
        Ok(self.backend.alloc_buffer(bytes, Placement::Device)?)
    }

    /// Reads `len` FP32 elements back from a host-visible buffer.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] if buffer readback fails.
    pub fn read_f32(&self, buf: &B::Buffer, len: usize) -> Result<Vec<f32>> {
        let raw = buf.as_bytes()?;
        let byte_len = len.saturating_mul(4).min(raw.len());
        Ok(raw[..byte_len]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    /// Reads `len` BF16 elements back from a host-visible buffer and widens to FP32.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] if buffer readback fails.
    pub fn read_bf16_as_f32(&self, buf: &B::Buffer, len: usize) -> Result<Vec<f32>> {
        let raw = buf.as_bytes()?;
        let byte_len = len.saturating_mul(2).min(raw.len());
        Ok(raw[..byte_len]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect())
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl CosyGpuRuntime<tensa_metal::MetalContext> {
    /// Initializes a BF16 Apple Metal GPU runtime from a shared `MetalContext`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] if `tensa-ops` metallib loading fails.
    pub fn on_metal(backend: Arc<tensa_metal::MetalContext>) -> Result<Self> {
        let ops_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&backend))?;
        Self::from_backend_and_lib(backend, ops_lib.library(), "metal")
    }
}

#[cfg(feature = "cuda")]
impl CosyGpuRuntime<tensa_cuda::CudaContext> {
    /// Initializes a BF16 NVIDIA CUDA GPU runtime from a shared `CudaContext`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] if `tensa-ops` NVRTC module loading fails.
    pub fn on_cuda(backend: Arc<tensa_cuda::CudaContext>) -> Result<Self> {
        let ops_lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&backend))?;
        Self::from_backend_and_lib(backend, ops_lib.library(), "cuda")
    }
}

/// GPU-resident linear projection preserving packed MLX Q4/Q8 quantization or dense BF16 weights.
pub enum GpuLinear<B: Backend> {
    /// Dense BF16 weight matrix `[out_features, in_features]` executed via `audio.gemm_tiled`.
    Dense {
        /// Device BF16 weight matrix `[out_features, in_features]`.
        weight_bf16: B::Buffer,
        /// Optional device BF16 bias vector `[out_features]`.
        bias_bf16: Option<B::Buffer>,
        /// Output row count `N`.
        out_features: usize,
        /// Input column count `K`.
        in_features: usize,
    },
    /// Packed MLX affine Q4/Q8 matrix executed via `infer.linear_affine` (zero host dequant).
    Quantized {
        /// Packed `u32` quantized weights `[out_features, in_features / (32 / bits)]`.
        packed_u32: B::Buffer,
        /// Per-group BF16 scales `[out_features, in_features / group_size]`.
        scales_bf16: B::Buffer,
        /// Per-group BF16 zero-point biases `[out_features, in_features / group_size]`.
        biases_bf16: B::Buffer,
        /// Optional device BF16 additive output bias `[out_features]`.
        bias_bf16: Option<B::Buffer>,
        /// Output row count `N`.
        out_features: usize,
        /// Input column count `K`.
        in_features: usize,
        /// Quantization bit width (`4` or `8`).
        bits: u32,
        /// Quantization group size (typically `64`).
        group_size: u32,
    },
}

impl<B: Backend> fmt::Debug for GpuLinear<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dense {
                out_features,
                in_features,
                ..
            } => f
                .debug_struct("GpuLinear::Dense")
                .field("out", out_features)
                .field("in", in_features)
                .finish_non_exhaustive(),
            Self::Quantized {
                out_features,
                in_features,
                bits,
                group_size,
                ..
            } => f
                .debug_struct("GpuLinear::Quantized")
                .field("out", out_features)
                .field("in", in_features)
                .field("bits", bits)
                .field("group_size", group_size)
                .finish_non_exhaustive(),
        }
    }
}

impl<B: Backend> GpuLinear<B> {
    /// Uploads a [`RawLinear`] + optional bias into GPU VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on device upload failure.
    pub fn upload(
        gpu: &CosyGpuRuntime<B>,
        raw: RawLinear,
        out_features: usize,
        in_features: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let bias_bf16 = bias.map(|b| gpu.upload_bf16_from_f32(b)).transpose()?;
        match raw {
            RawLinear::Dense(w) => Ok(Self::Dense {
                weight_bf16: gpu.upload_bf16_from_f32(&w)?,
                bias_bf16,
                out_features,
                in_features,
            }),
            RawLinear::Quantized(qm) => Self::upload_quantized(gpu, qm, bias_bf16),
        }
    }

    /// Uploads a dense FP32 `[out_features, in_features]` matrix as BF16 on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on upload failure.
    pub fn upload_dense(
        gpu: &CosyGpuRuntime<B>,
        weight: &[f32],
        out_features: usize,
        in_features: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let bias_bf16 = bias.map(|b| gpu.upload_bf16_from_f32(b)).transpose()?;
        Ok(Self::Dense {
            weight_bf16: gpu.upload_bf16_from_f32(weight)?,
            bias_bf16,
            out_features,
            in_features,
        })
    }

    /// Fuses 2 matrices sharing the same `in_features` (such as MLP `gate_proj` + `up_proj`) into
    /// a single vertical concatenation `[out_a + out_b, in_features]` for 1-dispatch
    /// `swiglu_split`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on shape mismatch or upload failure.
    pub fn upload_fused_pair(
        gpu: &CosyGpuRuntime<B>,
        a: (RawLinear, usize),
        b: (RawLinear, usize),
        in_features: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let total_out = a.1 + b.1;
        let bias_bf16 = bias.map(|v| gpu.upload_bf16_from_f32(v)).transpose()?;
        match (a.0, b.0) {
            (RawLinear::Quantized(qa), RawLinear::Quantized(qb))
                if qa.bits == qb.bits && qa.group_size == qb.group_size =>
            {
                let mut packed = Vec::with_capacity(qa.packed.len() + qb.packed.len());
                packed.extend_from_slice(&qa.packed);
                packed.extend_from_slice(&qb.packed);
                let mut scales = Vec::with_capacity(qa.scales.len() + qb.scales.len());
                scales.extend_from_slice(&qa.scales);
                scales.extend_from_slice(&qb.scales);
                let mut biases = Vec::with_capacity(qa.biases.len() + qb.biases.len());
                biases.extend_from_slice(&qa.biases);
                biases.extend_from_slice(&qb.biases);
                Self::upload_quantized(
                    gpu,
                    QuantizedMatrix {
                        packed,
                        scales,
                        biases,
                        out_features: total_out,
                        in_features,
                        bits: qa.bits,
                        group_size: qa.group_size,
                    },
                    bias_bf16,
                )
            }
            (ra, rb) => {
                let wa = ra.into_f32();
                let wb = rb.into_f32();
                let mut merged = Vec::with_capacity(wa.len() + wb.len());
                merged.extend_from_slice(&wa);
                merged.extend_from_slice(&wb);
                Ok(Self::Dense {
                    weight_bf16: gpu.upload_bf16_from_f32(&merged)?,
                    bias_bf16,
                    out_features: total_out,
                    in_features,
                })
            }
        }
    }

    /// Fuses 3 matrices sharing the same `in_features` (such as Q, K, V) into a single vertical
    /// concatenation `[out_q + out_k + out_v, in_features]` for 1-dispatch QKV projection.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on shape mismatch or upload failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_fused_triple(
        gpu: &CosyGpuRuntime<B>,
        a: (RawLinear, usize),
        b: (RawLinear, usize),
        c: (RawLinear, usize),
        in_features: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let total_out = a.1 + b.1 + c.1;
        let bias_bf16 = bias.map(|v| gpu.upload_bf16_from_f32(v)).transpose()?;
        match (a.0, b.0, c.0) {
            (RawLinear::Quantized(qa), RawLinear::Quantized(qb), RawLinear::Quantized(qc))
                if qa.bits == qb.bits
                    && qb.bits == qc.bits
                    && qa.group_size == qb.group_size
                    && qb.group_size == qc.group_size =>
            {
                let mut packed =
                    Vec::with_capacity(qa.packed.len() + qb.packed.len() + qc.packed.len());
                packed.extend_from_slice(&qa.packed);
                packed.extend_from_slice(&qb.packed);
                packed.extend_from_slice(&qc.packed);
                let mut scales =
                    Vec::with_capacity(qa.scales.len() + qb.scales.len() + qc.scales.len());
                scales.extend_from_slice(&qa.scales);
                scales.extend_from_slice(&qb.scales);
                scales.extend_from_slice(&qc.scales);
                let mut biases =
                    Vec::with_capacity(qa.biases.len() + qb.biases.len() + qc.biases.len());
                biases.extend_from_slice(&qa.biases);
                biases.extend_from_slice(&qb.biases);
                biases.extend_from_slice(&qc.biases);
                Self::upload_quantized(
                    gpu,
                    QuantizedMatrix {
                        packed,
                        scales,
                        biases,
                        out_features: total_out,
                        in_features,
                        bits: qa.bits,
                        group_size: qa.group_size,
                    },
                    bias_bf16,
                )
            }
            (ra, rb, rc) => {
                let wa = ra.into_f32();
                let wb = rb.into_f32();
                let wc = rc.into_f32();
                let mut merged = Vec::with_capacity(wa.len() + wb.len() + wc.len());
                merged.extend_from_slice(&wa);
                merged.extend_from_slice(&wb);
                merged.extend_from_slice(&wc);
                Ok(Self::Dense {
                    weight_bf16: gpu.upload_bf16_from_f32(&merged)?,
                    bias_bf16,
                    out_features: total_out,
                    in_features,
                })
            }
        }
    }

    fn upload_quantized(
        gpu: &CosyGpuRuntime<B>,
        qm: QuantizedMatrix,
        bias_bf16: Option<B::Buffer>,
    ) -> Result<Self> {
        Ok(Self::Quantized {
            packed_u32: gpu.upload_u32(&qm.packed)?,
            scales_bf16: gpu.upload_bf16_from_f32(&qm.scales)?,
            biases_bf16: gpu.upload_bf16_from_f32(&qm.biases)?,
            bias_bf16,
            out_features: qm.out_features,
            in_features: qm.in_features,
            bits: u32::from(qm.bits),
            group_size: qm.group_size as u32,
        })
    }

    /// Output width `N`.
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Dense { out_features, .. } | Self::Quantized { out_features, .. } => {
                *out_features
            }
        }
    }

    /// Input width `K`.
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Dense { in_features, .. } | Self::Quantized { in_features, .. } => *in_features,
        }
    }

    /// Encodes `y = x @ W^T [+ bias] [-> gelu] [+ y]` onto an open BF16 GPU `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on kernel dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_bf16<E: KernelEncoder<B>>(
        &self,
        gpu: &CosyGpuRuntime<B>,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        m: usize,
        apply_gelu: bool,
        add_residual: bool,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match self {
            Self::Dense {
                weight_bf16,
                bias_bf16,
                out_features,
                in_features,
            } => {
                if !add_residual {
                    gpu.encode_bf16_gemm_nt(
                        enc,
                        x,
                        weight_bf16.view(),
                        if apply_gelu {
                            None
                        } else {
                            bias_bf16.as_ref().map(|b| b.view())
                        },
                        y,
                        m,
                        *out_features,
                        *in_features,
                    )?;
                    if apply_gelu {
                        let bias_v = bias_bf16
                            .as_ref()
                            .map_or_else(|| gpu.zero_view(), |b| b.view());
                        gpu.audio().add_bias_act(
                            enc,
                            y,
                            bias_v,
                            gpu.zero_view(),
                            AudioInferBiasActParams {
                                m: m as u32,
                                n: *out_features as u32,
                                mode: 1,
                            },
                        )?;
                    }
                } else {
                    let (bias_view, has_bias) = match bias_bf16 {
                        Some(b) => (b.view(), 1u32),
                        None => (gpu.zero_view(), 0u32),
                    };
                    gpu.audio().gemm_tiled(
                        enc,
                        x,
                        weight_bf16.view(),
                        bias_view,
                        y,
                        AudioInferGemmParams {
                            m: m as u32,
                            n: *out_features as u32,
                            k: *in_features as u32,
                            has_bias,
                            apply_gelu: u32::from(apply_gelu),
                            add_residual: 1,
                        },
                    )?;
                }
            }
            Self::Quantized {
                packed_u32,
                scales_bf16,
                biases_bf16,
                bias_bf16,
                out_features,
                in_features,
                bits,
                group_size,
            } => {
                gpu.infer().linear_affine(
                    enc,
                    x,
                    packed_u32.view(),
                    scales_bf16.view(),
                    biases_bf16.view(),
                    y,
                    *bits,
                    InferQuantParams {
                        m: m as u32,
                        n: *out_features as u32,
                        k: *in_features as u32,
                        g: *group_size,
                        add_residual: u32::from(add_residual),
                    },
                )?;
                if let Some(b) = bias_bf16 {
                    gpu.audio().add_bias_act(
                        enc,
                        y,
                        b.view(),
                        gpu.zero_view(),
                        AudioInferBiasActParams {
                            m: m as u32,
                            n: *out_features as u32,
                            mode: u32::from(apply_gelu),
                        },
                    )?;
                } else if apply_gelu {
                    gpu.audio().add_bias_act(
                        enc,
                        y,
                        gpu.zero_view(),
                        gpu.zero_view(),
                        AudioInferBiasActParams {
                            m: m as u32,
                            n: *out_features as u32,
                            mode: 1,
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Appends all device weight/bias buffers owned by this linear layer into `out` for
    /// `ResidencySet` wiring.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Dense {
                weight_bf16,
                bias_bf16,
                ..
            } => {
                out.push(weight_bf16);
                if let Some(b) = bias_bf16 {
                    out.push(b);
                }
            }
            Self::Quantized {
                packed_u32,
                scales_bf16,
                biases_bf16,
                bias_bf16,
                ..
            } => {
                out.push(packed_u32);
                out.push(scales_bf16);
                out.push(biases_bf16);
                if let Some(b) = bias_bf16 {
                    out.push(b);
                }
            }
        }
    }

    /// Runs a standalone host `f32` -> GPU BF16 -> host `f32` linear projection (used for
    /// lightweight heads or setup projections).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on upload, dispatch, or readback failure.
    pub fn forward_f32(&self, gpu: &CosyGpuRuntime<B>, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let bx = gpu.upload_bf16_from_f32(x)?;
        let by = gpu.alloc_host_bf16(rows * self.out_features())?;
        let mut batch = gpu.backend().begin_batch()?;
        self.encode_bf16(gpu, &mut batch, bx.view(), by.view(), rows, false, false)?;
        batch.commit_and_wait()?;
        gpu.read_bf16_as_f32(&by, rows * self.out_features())
    }
}

/// GPU-resident FP32 1D convolution weights (`[C_out, C_in / groups, K]`) dispatched via
/// `SharedAudioInferOps::causal_conv1d_step_f32`.
pub struct GpuConv1d<B: Backend> {
    weight_f32: B::Buffer,
    bias_f32: B::Buffer,
    c_out: usize,
    c_in: usize,
    kernel_size: usize,
    groups: usize,
}

impl<B: Backend> fmt::Debug for GpuConv1d<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuConv1d")
            .field("c_out", &self.c_out)
            .field("c_in", &self.c_in)
            .field("k", &self.kernel_size)
            .field("groups", &self.groups)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuConv1d<B> {
    /// Uploads FP32 `[c_out, c_in / groups, kernel_size]` weights and `[c_out]` bias to GPU.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on upload failure.
    pub fn upload(
        gpu: &CosyGpuRuntime<B>,
        weight: &[f32],
        bias: &[f32],
        c_out: usize,
        c_in: usize,
        kernel_size: usize,
        groups: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight_f32: gpu.upload_f32(weight)?,
            bias_f32: gpu.upload_f32(bias)?,
            c_out,
            c_in,
            kernel_size,
            groups,
        })
    }

    /// Appends weight and bias buffers into `out` for `ResidencySet` wiring.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.weight_f32);
        out.push(&self.bias_f32);
    }

    /// Output channel count.
    #[must_use]
    pub const fn c_out(&self) -> usize {
        self.c_out
    }

    /// Input channel count.
    #[must_use]
    pub const fn c_in(&self) -> usize {
        self.c_in
    }

    /// Kernel width.
    #[must_use]
    pub const fn kernel_size(&self) -> usize {
        self.kernel_size
    }

    /// Encodes causal/lookahead Conv1d over `[c_in, seq_len]` channel-first input into
    /// `[c_out, seq_len]` output on an open `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Backend`] on dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_f32<'a, E: KernelEncoder<B>>(
        &self,
        gpu: &'a CosyGpuRuntime<B>,
        enc: &mut E,
        x: B::View<'a>,
        cache: Option<(B::View<'a>, usize)>,
        y: B::View<'a>,
        seq_len: usize,
        dilation: usize,
        right_pad: bool,
    ) -> Result<()> {
        let (cache_view, cache_len) = match cache {
            Some((v, l)) => (v, l),
            None => (gpu.zero_view(), 0),
        };
        gpu.audio().causal_conv1d_step_f32(
            enc,
            x,
            cache_view,
            self.weight_f32.view(),
            self.bias_f32.view(),
            y,
            AudioInferCausalConv1dParams {
                c_in: self.c_in as u32,
                c_out: self.c_out as u32,
                seq_len: seq_len as u32,
                kernel_size: self.kernel_size as u32,
                dilation: dilation as u32,
                groups: self.groups as u32,
                cache_len: cache_len as u32,
                right_pad: u32::from(right_pad),
                has_bias: 1,
            },
        )?;
        Ok(())
    }
}

/// Converts FP32 slice into packed little-endian raw bytes.
#[must_use]
pub fn f32_slice_to_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(4));
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Converts FP32 slice into packed little-endian BF16 raw bytes.
#[must_use]
pub fn f32_slice_to_bf16_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(2));
    for &v in data {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

/// Converts U32 slice into packed little-endian raw bytes.
#[must_use]
pub fn u32_slice_to_bytes(data: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(4));
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub use crate::gpu_accel::CosyGpuAccelerator;
