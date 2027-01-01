//! Zero-overhead runtime LoRA adapter overlay (`RuntimeLoraOverlay<B>`) and unified dispatch
//! bundle (`UnifiedLinearOps<'a, B>`) for [`super::SharedLinearWeight<B>`].
#![forbid(unsafe_code)]

use std::fmt;

use half::bf16;
use tensa_core::{Backend, BackendError, DeviceBuffer, DeviceView, Result};

use crate::{
    dense_bf16_ops::SharedDenseBf16Ops,
    gguf_quant::SharedGgufOps,
    infer::{InferLoraDownParams, InferLoraUpAddParams, SharedInferOps},
    nvfp::SharedNvfpOps,
    quant_ops::SharedQuantOps,
    train::SharedTrainOps,
};

const fn align_up_256(n: usize) -> usize {
    (n + 255) & !255
}

/// Device-resident low-rank LoRA adapter (`A: [rank, in_dim]`, `B: [out_dim, rank]`, BF16) that
/// applies an opt-in additive update `out += scale * ((x @ A^T) @ B^T)` onto any
/// [`super::SharedLinearWeight<B>`] format without mutating or dequantizing the base weights.
///
/// Non-LoRA forward paths (`encode_forward_bf16` or `lora: None`) pay zero extra GPU launches,
/// zero scratch traffic, and zero allocations.
pub struct RuntimeLoraOverlay<B: Backend> {
    /// Down-projection matrix `A` stored row-major BF16 `[rank, in_dim]`.
    pub lora_a: B::Buffer,
    /// Up-projection matrix `B` stored row-major BF16 `[out_dim, rank]`.
    pub lora_b: B::Buffer,
    /// Output feature dimension `N`.
    pub out_dim: usize,
    /// Input feature dimension `K`.
    pub in_dim: usize,
    /// Low-rank bottleneck dimension `R` (`rank > 0`).
    pub rank: usize,
    /// Scaling factor (typically `alpha / rank`).
    pub scale: f32,
}

impl<B: Backend> fmt::Debug for RuntimeLoraOverlay<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuntimeLoraOverlay")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("rank", &self.rank)
            .field("scale", &self.scale)
            .field("bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> RuntimeLoraOverlay<B> {
    /// Uploads raw little-endian BF16 bytes for `lora_a[rank, in_dim]` and
    /// `lora_b[out_dim, rank]` onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero dimensions, non-finite `scale`, or byte
    /// length mismatch, or propagates GPU upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bf16_bytes(
        dev: &B,
        lora_a_bytes: &[u8],
        lora_b_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        scale: f32,
    ) -> Result<Self> {
        const K: &str = "RuntimeLoraOverlay::from_bf16_bytes";
        validate_lora_geometry(
            K,
            lora_a_bytes.len(),
            lora_b_bytes.len(),
            out_dim,
            in_dim,
            rank,
            scale,
        )?;
        Ok(Self {
            lora_a: dev.device_buffer_from_slice(lora_a_bytes)?,
            lora_b: dev.device_buffer_from_slice(lora_b_bytes)?,
            out_dim,
            in_dim,
            rank,
            scale,
        })
    }

    /// Converts FP32 `lora_a[rank, in_dim]` and `lora_b[out_dim, rank]` slices to BF16 and
    /// uploads them onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero dimensions, non-finite `scale`, or slice
    /// length mismatch, or propagates GPU upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32_slices(
        dev: &B,
        lora_a: &[f32],
        lora_b: &[f32],
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        scale: f32,
    ) -> Result<Self> {
        let a_bytes = f32_to_bf16_bytes(lora_a);
        let b_bytes = f32_to_bf16_bytes(lora_b);
        Self::from_bf16_bytes(dev, &a_bytes, &b_bytes, out_dim, in_dim, rank, scale)
    }

    /// Wraps pre-uploaded BF16 device buffers `lora_a[rank, in_dim]` and `lora_b[out_dim, rank]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero dimensions, non-finite `scale`, or undersized
    /// buffers.
    pub fn from_buffers(
        lora_a: B::Buffer,
        lora_b: B::Buffer,
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        scale: f32,
    ) -> Result<Self> {
        const K: &str = "RuntimeLoraOverlay::from_buffers";
        validate_lora_geometry(
            K,
            lora_a.len_bytes(),
            lora_b.len_bytes(),
            out_dim,
            in_dim,
            rank,
            scale,
        )?;
        Ok(Self {
            lora_a,
            lora_b,
            out_dim,
            in_dim,
            rank,
            scale,
        })
    }

    /// Total device memory bytes occupied by `lora_a` and `lora_b`.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.lora_a.len_bytes() + self.lora_b.len_bytes()
    }

    /// Minimum pre-allocated scratch buffer bytes required for [`UnifiedLinearOps`] fused LoRA
    /// dispatch (`ops.infer.is_some()`): holds `low_f32[m, rank]`.
    #[must_use]
    pub const fn scratch_bytes_fused(m: usize, rank: usize) -> usize {
        m.saturating_mul(rank).saturating_mul(4)
    }

    /// Minimum pre-allocated scratch buffer bytes required for dense BF16 fallback LoRA dispatch
    /// (`ops.infer.is_none()`): holds 256-byte-aligned `low_bf16[m, rank]` followed by
    /// `delta_bf16[m, out_dim]`.
    #[must_use]
    pub const fn scratch_bytes_dense(m: usize, rank: usize, out_dim: usize) -> usize {
        align_up_256(m.saturating_mul(rank).saturating_mul(2))
            .saturating_add(m.saturating_mul(out_dim).saturating_mul(2))
    }

    /// Minimum pre-allocated scratch bytes required for this overlay under `ops` for batch `m`.
    #[must_use]
    pub const fn required_scratch_bytes(&self, ops: &UnifiedLinearOps<'_, B>, m: usize) -> usize {
        if ops.infer.is_some() {
            Self::scratch_bytes_fused(m, self.rank)
        } else {
            Self::scratch_bytes_dense(m, self.rank, self.out_dim)
        }
    }
}

/// Concrete dense BF16 linear backend carried by [`UnifiedLinearOps<'a, B>`] (zero virtual
/// dispatch, zero heap allocations).
pub(crate) enum DenseLinearBackend<'a, B: Backend> {
    /// Inference GPU dense BF16 pipelines (`SharedDenseBf16Ops`).
    Dense(&'a SharedDenseBf16Ops<B>),
    /// Portable training / CPU dense BF16 pipelines (`SharedTrainOps`).
    Train(&'a SharedTrainOps<B>),
}

impl<B: Backend> Clone for DenseLinearBackend<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for DenseLinearBackend<'_, B> {}

/// Borrowed zero-allocation dispatch bundle for [`super::SharedLinearWeight<B>`] across every
/// supported storage format (`Bf16`, `Quant`, `Marlin`, `BlockFp8`, `NvFp4`, `Gguf`) plus opt-in
/// [`RuntimeLoraOverlay<B>`].
pub struct UnifiedLinearOps<'a, B: Backend> {
    pub(crate) dense: DenseLinearBackend<'a, B>,
    /// MLX affine Q4/Q5/Q6/Q8 and Marlin Q4/Q8 GPU pipelines.
    pub quant: Option<&'a SharedQuantOps<B>>,
    /// Optional NVIDIA NVFP4 `[1, 16]` (W4A16 / Marlin) GPU pipelines.
    pub nvfp: Option<&'a SharedNvfpOps<B>>,
    /// Optional native GGUF (`Q4_K`/`Q6_K`/`Q8_0`/`IQ4_NL`/`IQ4_XS`/...) and 2D Block-FP8 ops.
    pub gguf: Option<&'a SharedGgufOps<B>>,
    /// Optional fused inference LoRA kernels (`infer_lora_down_bf16` + `infer_lora_up_add_bf16`).
    pub infer: Option<&'a SharedInferOps<B>>,
    /// Whether hardware matrix units (Metal 4 NAX / CUDA Tensor Cores) may be used for dense BF16.
    pub allow_nax: bool,
}

impl<B: Backend> Clone for UnifiedLinearOps<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for UnifiedLinearOps<'_, B> {}

impl<B: Backend> fmt::Debug for UnifiedLinearOps<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnifiedLinearOps")
            .field("has_quant", &self.quant.is_some())
            .field("has_nvfp", &self.nvfp.is_some())
            .field("has_gguf", &self.gguf.is_some())
            .field("has_infer", &self.infer.is_some())
            .field("allow_nax", &self.allow_nax)
            .finish_non_exhaustive()
    }
}

impl<'a, B: Backend> UnifiedLinearOps<'a, B> {
    /// Creates a GPU inference dispatch bundle backed by `dense` and `quant`.
    #[must_use]
    pub const fn new(dense: &'a SharedDenseBf16Ops<B>, quant: &'a SharedQuantOps<B>) -> Self {
        Self {
            dense: DenseLinearBackend::Dense(dense),
            quant: Some(quant),
            nvfp: None,
            gguf: None,
            infer: None,
            allow_nax: true,
        }
    }

    /// Creates a dense-only inference bundle (additional quantized ops can be attached via
    /// [`Self::with_quant`], [`Self::with_nvfp`], and [`Self::with_gguf`]).
    #[must_use]
    pub const fn dense_only(dense: &'a SharedDenseBf16Ops<B>) -> Self {
        Self {
            dense: DenseLinearBackend::Dense(dense),
            quant: None,
            nvfp: None,
            gguf: None,
            infer: None,
            allow_nax: true,
        }
    }

    /// Creates a portable bundle backed by [`SharedTrainOps<B>`] (runs natively across CPU,
    /// Metal, and CUDA for `Bf16`, `Quant`, and attached `Gguf` / `BlockFp8` / `NvFp4` ops).
    #[must_use]
    pub const fn from_train(train: &'a SharedTrainOps<B>) -> Self {
        Self {
            dense: DenseLinearBackend::Train(train),
            quant: None,
            nvfp: None,
            gguf: None,
            infer: None,
            allow_nax: true,
        }
    }

    /// Attaches [`SharedQuantOps<B>`] for MLX affine and Marlin Q4/Q8 weights.
    #[must_use]
    pub const fn with_quant(mut self, quant: &'a SharedQuantOps<B>) -> Self {
        self.quant = Some(quant);
        self
    }

    /// Attaches [`SharedNvfpOps<B>`] for native NVFP4 `[1, 16]` weights.
    #[must_use]
    pub const fn with_nvfp(mut self, nvfp: &'a SharedNvfpOps<B>) -> Self {
        self.nvfp = Some(nvfp);
        self
    }

    /// Attaches [`SharedGgufOps<B>`] for native GGUF and 2D Block-FP8 weights.
    #[must_use]
    pub const fn with_gguf(mut self, gguf: &'a SharedGgufOps<B>) -> Self {
        self.gguf = Some(gguf);
        self
    }

    /// Attaches [`SharedInferOps<B>`] for fused two-kernel FP32-intermediate BF16 LoRA overlays.
    #[must_use]
    pub const fn with_infer(mut self, infer: &'a SharedInferOps<B>) -> Self {
        self.infer = Some(infer);
        self
    }

    /// Controls whether Metal 4 NAX / CUDA Tensor Core dense BF16 GEMM paths are enabled.
    #[must_use]
    pub const fn with_allow_nax(mut self, allow_nax: bool) -> Self {
        self.allow_nax = allow_nax;
        self
    }

    /// Encodes `out_bf16[m, out_dim] += lora.scale * ((x_bf16 @ lora_a^T) @ lora_b^T)` using
    /// caller-provided pre-allocated `scratch` (zero per-call GPU allocations).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on dimension/scratch mismatches or propagates kernel
    /// dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_lora_overlay_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
        expected_out_dim: usize,
        expected_in_dim: usize,
        lora: &RuntimeLoraOverlay<B>,
        scratch: B::View<'_>,
    ) -> Result<()> {
        const K: &str = "UnifiedLinearOps::encode_lora_overlay_bf16";
        if m == 0 || lora.scale == 0.0 {
            return Ok(());
        }
        if lora.out_dim != expected_out_dim || lora.in_dim != expected_in_dim {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "LoRA dims ({}x{}) do not match base weight \
                     ({expected_out_dim}x{expected_in_dim})",
                    lora.out_dim, lora.in_dim
                ),
            });
        }
        let need = lora.required_scratch_bytes(self, m);
        if scratch.len_bytes() < need {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "LoRA scratch buffer too small ({} < {need} bytes)",
                    scratch.len_bytes()
                ),
            });
        }

        if let Some(infer) = self.infer {
            let m_u = to_u32(K, m)?;
            let r_u = to_u32(K, lora.rank)?;
            let k_u = to_u32(K, lora.in_dim)?;
            let n_u = to_u32(K, lora.out_dim)?;
            let low_view = scratch.subslice(0, m * lora.rank * 4)?;
            infer.lora_down(
                enc,
                x_bf16,
                lora.lora_a.view(),
                B::reborrow(low_view),
                InferLoraDownParams {
                    m: m_u,
                    r: r_u,
                    k: k_u,
                    scale: lora.scale,
                },
            )?;
            return infer.lora_up_add(
                enc,
                low_view,
                lora.lora_b.view(),
                out_bf16,
                InferLoraUpAddParams {
                    m: m_u,
                    n: n_u,
                    r: r_u,
                    out_row_stride: n_u,
                    col_offset: 0,
                    col_stride: 1,
                },
            );
        }

        let low_bytes = m * lora.rank * 2;
        let delta_off = align_up_256(low_bytes);
        let delta_bytes = m * lora.out_dim * 2;
        let low_view = scratch.subslice(0, low_bytes)?;
        let delta_view = scratch.subslice(delta_off, delta_bytes)?;
        let count = m * lora.out_dim;

        match self.dense {
            DenseLinearBackend::Dense(dense) => {
                dense.linear_bf16(
                    enc,
                    x_bf16,
                    lora.lora_a.view(),
                    None,
                    B::reborrow(low_view),
                    m,
                    lora.in_dim,
                    lora.rank,
                    self.allow_nax,
                )?;
                dense.linear_bf16(
                    enc,
                    low_view,
                    lora.lora_b.view(),
                    None,
                    B::reborrow(delta_view),
                    m,
                    lora.rank,
                    lora.out_dim,
                    self.allow_nax,
                )?;
                dense.add_scaled_bf16(
                    enc,
                    B::reborrow(out_bf16),
                    delta_view,
                    out_bf16,
                    lora.scale,
                    count,
                )
            }
            DenseLinearBackend::Train(train) => {
                train.bf16_gemm_nt(
                    enc,
                    B::reborrow(x_bf16),
                    lora.lora_a.view(),
                    None,
                    B::reborrow(x_bf16),
                    B::reborrow(low_view),
                    m,
                    lora.rank,
                    lora.in_dim,
                    false,
                )?;
                train.bf16_gemm_nt(
                    enc,
                    B::reborrow(low_view),
                    lora.lora_b.view(),
                    None,
                    B::reborrow(low_view),
                    B::reborrow(delta_view),
                    m,
                    lora.out_dim,
                    lora.rank,
                    false,
                )?;
                train.add_scaled_bf16(
                    enc,
                    B::reborrow(out_bf16),
                    delta_view,
                    out_bf16,
                    lora.scale,
                    count,
                )
            }
        }
    }
}

fn validate_lora_geometry(
    kernel: &'static str,
    a_len: usize,
    b_len: usize,
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    scale: f32,
) -> Result<()> {
    if out_dim == 0 || in_dim == 0 || rank == 0 {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "LoRA dimensions must be > 0 (out_dim={out_dim}, in_dim={in_dim}, rank={rank})"
            ),
        });
    }
    if !scale.is_finite() {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("non-finite LoRA scale {scale}"),
        });
    }
    let a_need = rank
        .checked_mul(in_dim)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "lora_a byte count overflow".to_owned(),
        })?;
    let b_need = out_dim
        .checked_mul(rank)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "lora_b byte count overflow".to_owned(),
        })?;
    if a_len != a_need {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("lora_a len {a_len} != expected {a_need} ({rank}x{in_dim})"),
        });
    }
    if b_len != b_need {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("lora_b len {b_len} != expected {b_need} ({out_dim}x{rank})"),
        });
    }
    Ok(())
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn to_u32(kernel: &'static str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("dimension {v} exceeds u32::MAX"),
    })
}
