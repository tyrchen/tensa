//! Unified all-format linear projection weight representation (`BF16`, MLX affine `Q4`–`Q8`,
//! Marlin `Q4`/`Q8`, 2D `BlockFp8`, NVIDIA `NvFp4`, native `Gguf`), opt-in zero-overhead
//! [`RuntimeLoraOverlay<B>`], and load-time quantization policy (`clade:DES-479`, `clade:RFC-176`).
//!
//! [`SharedLinearWeight<B>`] is a concrete enum with zero virtual dispatch and zero heap
//! allocations on hot forward paths. Existing `Bf16`, `Quant`, and `Marlin` paths retain identical
//! kernel launch sequences, while `BlockFp8`, `NvFp4`, and `Gguf` dispatch directly to the
//! optimized GPU kernels in [`crate::SharedGgufOps`] and [`crate::SharedNvfpOps`].
#![forbid(unsafe_code)]

mod lora;
mod nvfp_weight;

use std::{fmt, str::FromStr};

pub use lora::{RuntimeLoraOverlay, UnifiedLinearOps};
pub use nvfp_weight::NvfpWeight;
use serde::{Deserialize, Serialize};
use tensa_core::{
    Backend, BackendError, BlockFp8Weight, DeviceBuffer, QuantWeight, Result,
    quantize_bf16_mlx_affine,
};

use self::lora::DenseLinearBackend;
use crate::{
    gguf_quant::GgufWeight,
    quant_ops::{MarlinAffineWeight, SharedQuantOps, should_repack_affine_marlin},
};

/// Optional load-time quantization policy for dense BF16 projections (such as `lm_head` or
/// Attention `q/k/v/o` projections left in BF16 inside mixed-precision NVFP4/FP8 checkpoints).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoadTimeQuantBits {
    /// Keep native checkpoint precision (default).
    #[default]
    None,
    /// Quantize BF16 weights to MLX-compatible affine Q8 (or Marlin Q8 on CUDA SM80+) at load time.
    Q8,
    /// Quantize BF16 weights to MLX-compatible affine Q4 (or Marlin Q4 on CUDA SM80+) at load time.
    Q4,
}

impl LoadTimeQuantBits {
    /// Bit width when enabled (`Some(8)` or `Some(4)`), or `None` when disabled.
    #[must_use]
    pub const fn bits(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Q8 => Some(8),
            Self::Q4 => Some(4),
        }
    }

    /// Selects the largest supported affine group size (`64` or `32`) dividing `in_dim`, or `None`
    /// when `in_dim` is not a multiple of 32.
    #[must_use]
    pub const fn default_group_size(in_dim: usize) -> Option<u32> {
        if in_dim > 0 && in_dim.is_multiple_of(64) {
            Some(64)
        } else if in_dim > 0 && in_dim.is_multiple_of(32) {
            Some(32)
        } else {
            None
        }
    }
}

impl fmt::Display for LoadTimeQuantBits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::Q8 => f.write_str("q8"),
            Self::Q4 => f.write_str("q4"),
        }
    }
}

impl FromStr for LoadTimeQuantBits {
    type Err = BackendError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "bf16" | "off" | "0" => Ok(Self::None),
            "q8" | "int8" | "8" => Ok(Self::Q8),
            "q4" | "int4" | "4" => Ok(Self::Q4),
            other => Err(BackendError::InvalidArgs {
                kernel: "LoadTimeQuantBits::from_str",
                reason: format!(
                    "unsupported load-time quant mode `{other}` (expected none, q8, or q4)"
                ),
            }),
        }
    }
}

/// A concrete 2D inference projection weight `[out_dim, in_dim]` stored on device across all
/// first-class Tensa weight formats with zero virtual dispatch.
pub enum SharedLinearWeight<B: Backend> {
    /// Row-major dense BF16 matrix `[out_dim, in_dim]`.
    Bf16 {
        /// Device buffer containing `out_dim * in_dim` BF16 values.
        buf: B::Buffer,
        /// Output dimension `N`.
        out_dim: usize,
        /// Input dimension `K`.
        in_dim: usize,
    },
    /// Row-major MLX affine quantized matrix (`bits` in `{4, 5, 6, 8}`).
    Quant(QuantWeight<B>),
    /// Marlin tile-repacked affine `Q4`/`Q8` matrix for SM80+ Tensor Core GEMM/GEMV.
    Marlin(MarlinAffineWeight<B>),
    /// 2D block-scaled `F8E4M3` (`128×128`) weight matrix with per-block `F32` `scale_inv`.
    BlockFp8 {
        /// Device-resident 2D block-scaled FP8 weight.
        weight: BlockFp8Weight<B>,
    },
    /// Native NVIDIA NVFP4 `[1, 16]` (`E2M1` + `F8_E4M3` + `outer_scale`) weight matrix.
    NvFp4 {
        /// Device-resident row-major or Marlin-repacked NVFP4 weight.
        weight: NvfpWeight<B>,
    },
    /// Native packed GGUF quantized weight (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
    /// `IQ4_NL`, `IQ4_XS`).
    Gguf {
        /// Device-resident raw GGUF block weight.
        weight: GgufWeight<B>,
    },
}

impl<B: Backend> fmt::Debug for SharedLinearWeight<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bf16 {
                out_dim, in_dim, ..
            } => f
                .debug_struct("SharedLinearWeight::Bf16")
                .field("out_dim", out_dim)
                .field("in_dim", in_dim)
                .finish_non_exhaustive(),
            Self::Quant(q) => f.debug_tuple("SharedLinearWeight::Quant").field(q).finish(),
            Self::Marlin(m) => f
                .debug_tuple("SharedLinearWeight::Marlin")
                .field(m)
                .finish(),
            Self::BlockFp8 { weight } => f
                .debug_struct("SharedLinearWeight::BlockFp8")
                .field("weight", weight)
                .finish(),
            Self::NvFp4 { weight } => f
                .debug_struct("SharedLinearWeight::NvFp4")
                .field("weight", weight)
                .finish(),
            Self::Gguf { weight } => f
                .debug_struct("SharedLinearWeight::Gguf")
                .field("weight", weight)
                .finish(),
        }
    }
}

impl<B: Backend> SharedLinearWeight<B> {
    /// Uploads row-major BF16 weight bytes `[out_dim, in_dim]` onto `dev`, optionally quantizing
    /// at load time according to `quant_bits` (and repacking into Marlin tiles on CUDA SM80+ when
    /// `allow_marlin` is `true`).
    ///
    /// Pass `allow_marlin = false` for `lm_head` weights so fused `lm_head_argmax` kernels remain
    /// active on `Quant` / `Bf16` storage.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on byte length mismatch, or propagates GPU upload
    /// errors.
    pub fn from_bf16_bytes(
        dev: &B,
        bf16_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
        quant_bits: LoadTimeQuantBits,
        allow_marlin: bool,
    ) -> Result<Self> {
        const K: &str = "SharedLinearWeight::from_bf16_bytes";
        let expected_bytes = out_dim.saturating_mul(in_dim).saturating_mul(2);
        if bf16_bytes.len() != expected_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "BF16 byte len {} != expected {} ({out_dim}x{in_dim})",
                    bf16_bytes.len(),
                    expected_bytes
                ),
            });
        }
        if let (Some(bits), Some(group_size)) = (
            quant_bits.bits(),
            LoadTimeQuantBits::default_group_size(in_dim),
        ) {
            if allow_marlin && should_repack_affine_marlin(dev) {
                return Ok(Self::Marlin(MarlinAffineWeight::from_bf16_bytes(
                    dev, bf16_bytes, out_dim, in_dim, bits, group_size,
                )?));
            }
            let (w_q, scales, biases) =
                quantize_bf16_mlx_affine(bf16_bytes, out_dim, in_dim, bits, group_size)?;
            let mut s_bytes = Vec::with_capacity(scales.len() * 2);
            for s in scales {
                s_bytes.extend_from_slice(&s.to_le_bytes());
            }
            let mut b_bytes = Vec::with_capacity(biases.len() * 2);
            for b in biases {
                b_bytes.extend_from_slice(&b.to_le_bytes());
            }
            return Ok(Self::Quant(QuantWeight {
                w_q: dev.device_buffer_from_slice(&w_q)?,
                scales: dev.device_buffer_from_slice(&s_bytes)?,
                biases: dev.device_buffer_from_slice(&b_bytes)?,
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                bits,
                group_size,
            }));
        }
        Ok(Self::Bf16 {
            buf: dev.device_buffer_from_slice(bf16_bytes)?,
            out_dim,
            in_dim,
        })
    }

    /// Uploads raw MLX affine quantized bytes (`w_q`, BF16 `scales_bf16_bytes`, BF16
    /// `biases_bf16_bytes`), automatically repacking `Q4`/`Q8` weights into Marlin tiles on CUDA
    /// SM80+ when `allow_marlin` is `true`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid quantization geometry or propagates GPU
    /// upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mlx_quant_bf16_bytes(
        dev: &B,
        w_q: &[u8],
        scales_bf16_bytes: &[u8],
        biases_bf16_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
        allow_marlin: bool,
    ) -> Result<Self> {
        if allow_marlin && matches!(bits, 4 | 8) && should_repack_affine_marlin(dev) {
            return Ok(Self::Marlin(MarlinAffineWeight::from_mlx_quant_bf16_bytes(
                dev,
                w_q,
                scales_bf16_bytes,
                biases_bf16_bytes,
                out_dim,
                in_dim,
                bits,
                group_size,
            )?));
        }
        Ok(Self::Quant(QuantWeight {
            w_q: dev.device_buffer_from_slice(w_q)?,
            scales: dev.device_buffer_from_slice(scales_bf16_bytes)?,
            biases: dev.device_buffer_from_slice(biases_bf16_bytes)?,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            bits,
            group_size,
        }))
    }

    /// Wraps an already-allocated BF16 device buffer without re-uploading.
    #[must_use]
    pub const fn from_bf16_buffer(buf: B::Buffer, out_dim: usize, in_dim: usize) -> Self {
        Self::Bf16 {
            buf,
            out_dim,
            in_dim,
        }
    }

    /// Wraps a device-resident 2D block-scaled FP8 weight.
    #[must_use]
    pub const fn from_block_fp8(weight: BlockFp8Weight<B>) -> Self {
        Self::BlockFp8 { weight }
    }

    /// Wraps a device-resident NVFP4 `[1, 16]` weight.
    #[must_use]
    pub const fn from_nvfp4(weight: NvfpWeight<B>) -> Self {
        Self::NvFp4 { weight }
    }

    /// Wraps a device-resident native packed GGUF weight.
    #[must_use]
    pub const fn from_gguf(weight: GgufWeight<B>) -> Self {
        Self::Gguf { weight }
    }

    /// Logical `(out_dim, in_dim)` matrix dimensions.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        match self {
            Self::Bf16 {
                out_dim, in_dim, ..
            } => (*out_dim, *in_dim),
            Self::Quant(q) => (q.out_dim as usize, q.in_dim as usize),
            Self::Marlin(m) => (m.out_dim as usize, m.in_dim as usize),
            Self::BlockFp8 { weight } => (weight.out_dim as usize, weight.in_dim as usize),
            Self::NvFp4 { weight } => (weight.out_dim, weight.in_dim),
            Self::Gguf { weight } => (weight.out_dim as usize, weight.in_dim as usize),
        }
    }

    /// Total device memory bytes occupied by this weight.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { buf, .. } => buf.len_bytes(),
            Self::Quant(q) => q.memory_bytes(),
            Self::Marlin(m) => m.memory_bytes(),
            Self::BlockFp8 { weight } => weight.memory_bytes(),
            Self::NvFp4 { weight } => weight.memory_bytes(),
            Self::Gguf { weight } => weight.memory_bytes(),
        }
    }

    /// Borrows the underlying BF16 buffer when stored in dense BF16 format.
    #[must_use]
    pub const fn as_bf16(&self) -> Option<&B::Buffer> {
        match self {
            Self::Bf16 { buf, .. } => Some(buf),
            Self::Quant(_)
            | Self::Marlin(_)
            | Self::BlockFp8 { .. }
            | Self::NvFp4 { .. }
            | Self::Gguf { .. } => None,
        }
    }

    /// Encodes `out[m, out_dim] = x[m, in_dim] @ W^T` across ALL six storage formats (`Bf16`,
    /// `Quant`, `Marlin`, `BlockFp8`, `NvFp4`, `Gguf`) with zero virtual dispatch, zero heap
    /// allocations, and zero extra launches on non-LoRA hot paths.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the required format-specific ops bundle is missing
    /// or dimensions overflow, or propagates kernel dispatch errors.
    pub fn encode_forward_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &UnifiedLinearOps<'_, B>,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        const K: &str = "SharedLinearWeight::encode_forward_bf16";
        if m == 0 {
            return Ok(());
        }
        match self {
            Self::Bf16 {
                buf,
                out_dim,
                in_dim,
            } => match ops.dense {
                DenseLinearBackend::Dense(dense) => {
                    if let Some(qops) = ops.quant
                        && qops.linear_bf16_cuda(
                            enc,
                            B::reborrow(x_bf16),
                            buf.view(),
                            B::reborrow(out_bf16),
                            m,
                            *in_dim,
                            *out_dim,
                        )?
                    {
                        return Ok(());
                    }
                    dense.linear_bf16(
                        enc,
                        x_bf16,
                        buf.view(),
                        None,
                        out_bf16,
                        m,
                        *in_dim,
                        *out_dim,
                        ops.allow_nax,
                    )
                }
                DenseLinearBackend::Train(train) => train.bf16_gemm_nt(
                    enc,
                    B::reborrow(x_bf16),
                    buf.view(),
                    None,
                    B::reborrow(x_bf16),
                    out_bf16,
                    m,
                    *out_dim,
                    *in_dim,
                    false,
                ),
            },
            Self::Quant(q) => {
                if let Some(qops) = ops.quant {
                    let m_u = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
                        kernel: K,
                        reason: format!("m ({m}) exceeds u32"),
                    })?;
                    qops.linear_affine_quantized(enc, x_bf16, q.as_view(), out_bf16, m_u)
                } else if let DenseLinearBackend::Train(train) = ops.dense {
                    train.qmm_nt_bf16(enc, x_bf16, q.as_view(), out_bf16, m, 1.0, 0.0)
                } else {
                    Err(BackendError::InvalidArgs {
                        kernel: K,
                        reason: "MLX Quant weight requires SharedQuantOps or SharedTrainOps in \
                                 UnifiedLinearOps"
                            .to_owned(),
                    })
                }
            }
            Self::Marlin(mw) => {
                let qops = ops.quant.ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "Marlin weight requires SharedQuantOps in UnifiedLinearOps".to_owned(),
                })?;
                let m_u = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("m ({m}) exceeds u32"),
                })?;
                qops.linear_marlin_affine(enc, x_bf16, mw.as_view(), out_bf16, m_u)
            }
            Self::BlockFp8 { weight } => {
                let gops = ops.gguf.ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "BlockFp8 weight requires SharedGgufOps in UnifiedLinearOps".to_owned(),
                })?;
                gops.linear_block_fp8_bf16(enc, x_bf16, weight.as_view(), out_bf16, m)
            }
            Self::NvFp4 { weight } => {
                let nops = ops.nvfp.ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "NvFp4 weight requires SharedNvfpOps in UnifiedLinearOps".to_owned(),
                })?;
                if weight.is_marlin {
                    nops.linear_nvfp4_marlin(enc, x_bf16, weight.as_view(), out_bf16, m, false)
                } else {
                    nops.linear_nvfp4(enc, x_bf16, weight.as_view(), out_bf16, m, false)
                }
            }
            Self::Gguf { weight } => {
                let gops = ops.gguf.ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "Gguf weight requires SharedGgufOps in UnifiedLinearOps".to_owned(),
                })?;
                gops.linear_gguf_bf16(enc, x_bf16, weight.as_view(), out_bf16, m)
            }
        }
    }

    /// Encodes `out[m, out_dim] = x[m, in_dim] @ W^T (+ lora.scale * (x @ A^T) @ B^T)` using
    /// caller-provided pre-allocated `lora_scratch` when `lora` is `Some`.
    ///
    /// When `lora` is `None`, delegates directly to [`Self::encode_forward_bf16`] with zero extra
    /// kernel launches or scratch requirements.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `lora` is `Some` without `lora_scratch`, if
    /// dimensions/scratch sizes mismatch, or propagates base/LoRA kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_bf16_with_lora(
        &self,
        enc: &mut B::Batch,
        ops: &UnifiedLinearOps<'_, B>,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
        lora: Option<&RuntimeLoraOverlay<B>>,
        lora_scratch: Option<B::View<'_>>,
    ) -> Result<()> {
        self.encode_forward_bf16(enc, ops, B::reborrow(x_bf16), B::reborrow(out_bf16), m)?;
        let Some(overlay) = lora else {
            return Ok(());
        };
        if m == 0 || overlay.scale == 0.0 {
            return Ok(());
        }
        let scratch = lora_scratch.ok_or_else(|| BackendError::InvalidArgs {
            kernel: "SharedLinearWeight::encode_forward_bf16_with_lora",
            reason: "pre-allocated lora_scratch view is required when RuntimeLoraOverlay is active"
                .to_owned(),
        })?;
        let (out_dim, in_dim) = self.dims();
        ops.encode_lora_overlay_bf16(enc, x_bf16, out_bf16, m, out_dim, in_dim, overlay, scratch)
    }

    /// Encodes `out[m, out_dim] = x[m, in_dim] @ W^T`, dispatching Marlin and MLX quantized paths
    /// via `quant_ops` and delegating dense BF16 to `bf16_linear`.
    ///
    /// Preserves exact backward-compatible kernel launch sequences for `Bf16`, `Quant`, and
    /// `Marlin`. For `BlockFp8`, `NvFp4`, and `Gguf` weights, use [`Self::encode_forward_bf16`].
    ///
    /// # Errors
    ///
    /// Propagates validation or kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_with<F>(
        &self,
        enc: &mut B::Batch,
        quant_ops: &SharedQuantOps<B>,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
        bf16_linear: F,
    ) -> Result<()>
    where
        F: FnOnce(
            &mut B::Batch,
            B::View<'_>,
            B::View<'_>,
            B::View<'_>,
            usize,
            usize,
            usize,
        ) -> Result<()>,
    {
        const K: &str = "SharedLinearWeight::linear_bf16_with";
        match self {
            Self::Bf16 {
                buf,
                out_dim,
                in_dim,
            } => bf16_linear(enc, x_bf16, buf.view(), out_bf16, m, *in_dim, *out_dim),
            Self::Quant(q) => {
                let m_u = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("m ({m}) exceeds u32"),
                })?;
                quant_ops.linear_affine_quantized(enc, x_bf16, q.as_view(), out_bf16, m_u)
            }
            Self::Marlin(mw) => {
                let m_u = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("m ({m}) exceeds u32"),
                })?;
                quant_ops.linear_marlin_affine(enc, x_bf16, mw.as_view(), out_bf16, m_u)
            }
            Self::BlockFp8 { .. } | Self::NvFp4 { .. } | Self::Gguf { .. } => {
                Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: "BlockFp8/NvFp4/Gguf weights require \
                             SharedLinearWeight::encode_forward_bf16 with UnifiedLinearOps"
                        .to_owned(),
                })
            }
        }
    }

    /// Encodes single-token fused `lm_head + argmax` (`4 B` D2H) when supported by this weight
    /// storage (`Bf16` or row-major `Quant`). Returns `Ok(false)` for `Marlin`, `BlockFp8`,
    /// `NvFp4`, and `Gguf` storage so callers can cleanly fall back to full logits + argmax.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn lm_head_argmax_u32(
        &self,
        enc: &mut B::Batch,
        quant_ops: &SharedQuantOps<B>,
        x_bf16: B::View<'_>,
        partial_vals_f32: B::View<'_>,
        partial_idxs_u32: B::View<'_>,
        out_idx_u32: B::View<'_>,
    ) -> Result<bool> {
        match self {
            Self::Quant(q) => {
                quant_ops.lm_head_argmax_quantized(
                    enc,
                    x_bf16,
                    q.as_view(),
                    partial_vals_f32,
                    partial_idxs_u32,
                    out_idx_u32,
                )?;
                Ok(true)
            }
            Self::Bf16 {
                buf,
                out_dim,
                in_dim,
            } => {
                quant_ops.lm_head_argmax_bf16(
                    enc,
                    x_bf16,
                    buf.view(),
                    partial_vals_f32,
                    partial_idxs_u32,
                    out_idx_u32,
                    *out_dim as u32,
                    *in_dim as u32,
                )?;
                Ok(true)
            }
            Self::Marlin(_) | Self::BlockFp8 { .. } | Self::NvFp4 { .. } | Self::Gguf { .. } => {
                Ok(false)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_time_quant_bits_parses_and_formats() {
        assert_eq!(
            "none".parse::<LoadTimeQuantBits>().ok(),
            Some(LoadTimeQuantBits::None)
        );
        assert_eq!(
            "bf16".parse::<LoadTimeQuantBits>().ok(),
            Some(LoadTimeQuantBits::None)
        );
        assert_eq!(
            "q8".parse::<LoadTimeQuantBits>().ok(),
            Some(LoadTimeQuantBits::Q8)
        );
        assert_eq!(
            "int4".parse::<LoadTimeQuantBits>().ok(),
            Some(LoadTimeQuantBits::Q4)
        );
        assert!("fp3".parse::<LoadTimeQuantBits>().is_err());

        assert_eq!(LoadTimeQuantBits::None.bits(), None);
        assert_eq!(LoadTimeQuantBits::Q8.bits(), Some(8));
        assert_eq!(LoadTimeQuantBits::Q4.bits(), Some(4));
        assert_eq!(LoadTimeQuantBits::Q8.to_string(), "q8");
        assert_eq!(LoadTimeQuantBits::default_group_size(128), Some(64));
        assert_eq!(LoadTimeQuantBits::default_group_size(96), Some(32));
        assert_eq!(LoadTimeQuantBits::default_group_size(48), None);
        assert_eq!(LoadTimeQuantBits::default_group_size(0), None);
    }
}
