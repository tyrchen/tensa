//! CPU-preloaded and GPU-resident FP8/BF16 linear layers (`PreloadedLinear`, `WanLinear`).
#![forbid(unsafe_code)]

use half::bf16;
use safetensors::Dtype as StDtype;
#[cfg(feature = "cuda")]
use tensa_core::DeviceBuffer;
use tensa_core::{SafetensorsRepo, quantize_f32_to_f8e4m3_per_tensor};

use super::{BufferSlice, LoraMergeScratch, ScopedBatch, SharedBuffer, WanGpu};
use crate::core::{
    error::{Result, WanError},
    lora::WanLoraSet,
};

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
