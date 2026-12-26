//! Direct-`pread` safetensors loader backed by [`tensa_core::SafetensorsRepo`], load-time FP32
//! `BatchNorm1d` folding for Conformer depthwise convolutions, and GPU online `Q8`/`Q4` weight
//! quantization.

use std::path::Path;

use half::bf16;
use tensa_core::SafetensorsRepo;

use crate::{
    core::Precision,
    metal_runtime::{
        MetalError,
        context::{MetalBuffer, MetalContext, MetalResidencySet},
        ops::MetalOps,
    },
};

/// Zero-copy, direct-`pread` safetensors reader supporting both single `model.safetensors` and
/// sharded `model.safetensors.index.json` checkpoints via [`tensa_core::SafetensorsRepo`].
#[derive(Debug)]
pub struct SafetensorsReader {
    repo: SafetensorsRepo,
}

impl SafetensorsReader {
    /// Opens a model directory containing either `model.safetensors` or
    /// `model.safetensors.index.json`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing files or malformed safetensors headers.
    pub fn open_dir(model_dir: &Path) -> Result<Self, MetalError> {
        let repo =
            SafetensorsRepo::open(model_dir).map_err(|e| MetalError::Safetensors(e.to_string()))?;
        Ok(Self { repo })
    }

    /// Returns `true` if `name` exists in the checkpoint.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.repo.contains(name)
    }

    /// Returns the shape of `name`.
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] if `name` is missing.
    pub fn shape(&self, name: &str) -> Result<&[usize], MetalError> {
        self.repo
            .meta(name)
            .map(|m| m.shape.as_slice())
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))
    }

    /// Reads raw bytes for `name` via `pread`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if missing or read fails.
    pub fn read_raw(&self, name: &str) -> Result<(Vec<u8>, String, Vec<usize>), MetalError> {
        let (meta, buf) = self
            .repo
            .read_vec(name)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        Ok((buf, meta.dtype_str().to_owned(), meta.shape.clone()))
    }

    /// Reads a tensor as `Vec<f32>` (supporting `BF16`, `F16`, and `F32` storage).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor or unsupported dtype.
    pub fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), MetalError> {
        let (raw, dtype, shape) = self.read_raw(name)?;
        let out = match dtype.as_str() {
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect(),
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            other => {
                return Err(MetalError::Safetensors(format!(
                    "unsupported dtype '{other}' for tensor '{name}'"
                )));
            }
        };
        Ok((out, shape))
    }

    /// Uploads a tensor directly into a BF16 [`MetalBuffer`] (converting F32/F16 to BF16 if needed)
    /// and registers it in `residency`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on read or GPU allocation failure.
    pub fn load_bf16(
        &self,
        ctx: &MetalContext,
        residency: &mut MetalResidencySet,
        name: &str,
    ) -> Result<(MetalBuffer, Vec<usize>), MetalError> {
        let (raw, dtype, shape) = self.read_raw(name)?;
        let buf = if dtype == "BF16" {
            ctx.buffer_from_bytes(&raw)?
        } else {
            let (vals, _) = self.read_f32(name)?;
            let bf: Vec<u16> = vals
                .into_iter()
                .map(|v| bf16::from_f32(v).to_bits())
                .collect();
            ctx.buffer_from_slice(&bf)?
        };
        residency.add_buffer(&buf);
        Ok((buf, shape))
    }

    /// Loads a 2D weight matrix `[out_dim, in_dim]` in the requested [`Precision`] (performing
    /// load-time GPU online quantization for `Q8` and `Q4`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, wrong rank, or GPU failure.
    pub fn load_weight_matrix(
        &self,
        ctx: &MetalContext,
        ops: &MetalOps,
        residency: &mut MetalResidencySet,
        name: &str,
        precision: Precision,
    ) -> Result<WeightMatrix, MetalError> {
        let (raw, dtype, shape) = self.read_raw(name)?;
        if shape.len() != 2 && !(shape.len() == 3 && shape[2] == 1) {
            return Err(MetalError::Shape(format!(
                "expected 2D (or [O,I,1]) matrix for '{name}', got {shape:?}"
            )));
        }
        let out_dim = shape[0];
        let in_dim = shape[1];

        let bf16_buf = if dtype == "BF16" {
            ctx.buffer_from_bytes(&raw)?
        } else {
            let (vals, _) = self.read_f32(name)?;
            let bf: Vec<u16> = vals
                .into_iter()
                .map(|v| bf16::from_f32(v).to_bits())
                .collect();
            ctx.buffer_from_slice(&bf)?
        };

        if precision == Precision::Bf16 || !in_dim.is_multiple_of(64) {
            residency.add_buffer(&bf16_buf);
            return Ok(WeightMatrix::Bf16 {
                weights: bf16_buf,
                out_dim,
                in_dim,
            });
        }

        let num_groups = in_dim.div_ceil(64);
        let scales = ctx.alloc_buffer(out_dim * num_groups * 2)?;
        let zeros = ctx.alloc_buffer(out_dim * num_groups * 2)?;

        match precision {
            Precision::Q8 => {
                let q_buf = ctx.alloc_buffer(out_dim * in_dim)?;
                let batch = ctx.begin_batch()?;
                ops.requantize_q8(&batch, &bf16_buf, &q_buf, &scales, &zeros, out_dim, in_dim)?;
                batch.commit_and_wait()?;
                residency.add_buffer(&q_buf);
                residency.add_buffer(&scales);
                residency.add_buffer(&zeros);
                Ok(WeightMatrix::Q8 {
                    weights: q_buf,
                    scales,
                    zeros,
                    out_dim,
                    in_dim,
                })
            }
            Precision::Q4 => {
                let packed_cols = in_dim.div_ceil(2);
                let q_buf = ctx.alloc_buffer(out_dim * packed_cols)?;
                let batch = ctx.begin_batch()?;
                ops.requantize_q4(&batch, &bf16_buf, &q_buf, &scales, &zeros, out_dim, in_dim)?;
                batch.commit_and_wait()?;
                residency.add_buffer(&q_buf);
                residency.add_buffer(&scales);
                residency.add_buffer(&zeros);
                Ok(WeightMatrix::Q4 {
                    weights: q_buf,
                    scales,
                    zeros,
                    out_dim,
                    in_dim,
                })
            }
            Precision::Bf16 => unreachable!(),
        }
    }

    /// Loads a Conformer depthwise Conv1d (`[C, 1, K]` + `[C]` bias) and folds its following
    /// `BatchNorm1d` (`weight`, `bias`, `running_mean`, `running_var`, `eps=1e-5`) in FP32 before
    /// uploading BF16 `(folded_weight, folded_bias)` to GPU.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any tensor is missing or shapes mismatch.
    pub fn load_folded_dw_conv1d(
        &self,
        ctx: &MetalContext,
        residency: &mut MetalResidencySet,
        conv_prefix: &str,
        bn_prefix: &str,
    ) -> Result<(MetalBuffer, MetalBuffer), MetalError> {
        let (dw_w, dw_shape) = self.read_f32(&format!("{conv_prefix}.weight"))?;
        let (dw_b, _) = self.read_f32(&format!("{conv_prefix}.bias"))?;
        let (bn_w, _) = self.read_f32(&format!("{bn_prefix}.weight"))?;
        let (bn_b, _) = self.read_f32(&format!("{bn_prefix}.bias"))?;
        let (bn_mean, _) = self.read_f32(&format!("{bn_prefix}.running_mean"))?;
        let (bn_var, _) = self.read_f32(&format!("{bn_prefix}.running_var"))?;

        if dw_shape.len() != 3 || dw_shape[1] != 1 {
            return Err(MetalError::Shape(format!(
                "expected [C, 1, K] for {conv_prefix}.weight, got {dw_shape:?}"
            )));
        }
        let channels = dw_shape[0];
        let k_size = dw_shape[2];
        let eps = 1e-5_f32;

        let mut folded_w = Vec::with_capacity(channels * k_size);
        let mut folded_b = Vec::with_capacity(channels);
        for c in 0..channels {
            let scale = bn_w[c] / (bn_var[c] + eps).sqrt();
            for k in 0..k_size {
                let w = dw_w[c * k_size + k] * scale;
                folded_w.push(bf16::from_f32(w).to_bits());
            }
            let b = (dw_b[c] - bn_mean[c]) * scale + bn_b[c];
            folded_b.push(bf16::from_f32(b).to_bits());
        }

        let w_buf = ctx.buffer_from_slice(&folded_w)?;
        let b_buf = ctx.buffer_from_slice(&folded_b)?;
        residency.add_buffer(&w_buf);
        residency.add_buffer(&b_buf);
        Ok((w_buf, b_buf))
    }

    /// Reads and concatenates multiple 1D/ND tensors along their leading dimension into a single
    /// contiguous BF16 [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if any tensor is missing or upload fails.
    pub fn load_stacked_bf16(
        &self,
        ctx: &MetalContext,
        residency: &mut MetalResidencySet,
        names: &[&str],
    ) -> Result<MetalBuffer, MetalError> {
        let mut bytes: Vec<u8> = Vec::new();
        for &name in names {
            let (raw, dtype, _) = self.read_raw(name)?;
            if dtype == "BF16" {
                bytes.extend_from_slice(&raw);
            } else {
                let (vals, _) = self.read_f32(name)?;
                for v in vals {
                    bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
        }
        let buf = ctx.buffer_from_bytes(&bytes)?;
        residency.add_buffer(&buf);
        Ok(buf)
    }

    /// Loads and row-stacks multiple 2D weight matrices `[O_i, K]` into a single fused
    /// `[sum(O_i), K]` [`WeightMatrix`] (quantizing once on GPU when `Q8` or `Q4` is requested).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, mismatched `in_dim`, or GPU failure.
    pub fn load_stacked_weight_matrix(
        &self,
        ctx: &MetalContext,
        ops: &MetalOps,
        residency: &mut MetalResidencySet,
        names: &[&str],
        precision: Precision,
    ) -> Result<WeightMatrix, MetalError> {
        if names.is_empty() {
            return Err(MetalError::Shape(
                "load_stacked_weight_matrix requires at least one tensor".to_owned(),
            ));
        }
        let mut total_out = 0usize;
        let mut expected_in: Option<usize> = None;
        let mut stacked_bytes: Vec<u8> = Vec::new();

        for &name in names {
            let (raw, dtype, shape) = self.read_raw(name)?;
            if shape.len() != 2 && !(shape.len() == 3 && shape[2] == 1) {
                return Err(MetalError::Shape(format!(
                    "expected 2D (or [O,I,1]) matrix for '{name}', got {shape:?}"
                )));
            }
            let out_i = shape[0];
            let in_i = shape[1];
            match expected_in {
                Some(k) if k != in_i => {
                    return Err(MetalError::Shape(format!(
                        "mismatched in_dim for stacked '{name}': expected {k}, got {in_i}"
                    )));
                }
                None => expected_in = Some(in_i),
                _ => {}
            }
            total_out += out_i;
            if dtype == "BF16" {
                stacked_bytes.extend_from_slice(&raw);
            } else {
                let (vals, _) = self.read_f32(name)?;
                for v in vals {
                    stacked_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
        }

        let in_dim = expected_in.unwrap_or(0);
        let bf16_buf = ctx.buffer_from_bytes(&stacked_bytes)?;
        if precision == Precision::Bf16 || !in_dim.is_multiple_of(64) {
            residency.add_buffer(&bf16_buf);
            return Ok(WeightMatrix::Bf16 {
                weights: bf16_buf,
                out_dim: total_out,
                in_dim,
            });
        }

        let num_groups = in_dim.div_ceil(64);
        let scales = ctx.alloc_buffer(total_out * num_groups * 2)?;
        let zeros = ctx.alloc_buffer(total_out * num_groups * 2)?;

        match precision {
            Precision::Q8 => {
                let q_buf = ctx.alloc_buffer(total_out * in_dim)?;
                let batch = ctx.begin_batch()?;
                ops.requantize_q8(
                    &batch, &bf16_buf, &q_buf, &scales, &zeros, total_out, in_dim,
                )?;
                batch.commit_and_wait()?;
                residency.add_buffer(&q_buf);
                residency.add_buffer(&scales);
                residency.add_buffer(&zeros);
                Ok(WeightMatrix::Q8 {
                    weights: q_buf,
                    scales,
                    zeros,
                    out_dim: total_out,
                    in_dim,
                })
            }
            Precision::Q4 => {
                let packed_cols = in_dim.div_ceil(2);
                let q_buf = ctx.alloc_buffer(total_out * packed_cols)?;
                let batch = ctx.begin_batch()?;
                ops.requantize_q4(
                    &batch, &bf16_buf, &q_buf, &scales, &zeros, total_out, in_dim,
                )?;
                batch.commit_and_wait()?;
                residency.add_buffer(&q_buf);
                residency.add_buffer(&scales);
                residency.add_buffer(&zeros);
                Ok(WeightMatrix::Q4 {
                    weights: q_buf,
                    scales,
                    zeros,
                    out_dim: total_out,
                    in_dim,
                })
            }
            Precision::Bf16 => unreachable!(),
        }
    }

    /// Loads a 1D convolution weight `[C_out, C_in, K]` and transposes it at load time to
    /// `[C_out, K, C_in]` BF16 so GPU kernels can issue coalesced 4-element vector loads along
    /// `C_in`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the tensor is missing, not rank-3, or upload fails.
    pub fn load_conv1d_transposed_bf16(
        &self,
        ctx: &MetalContext,
        residency: &mut MetalResidencySet,
        name: &str,
    ) -> Result<MetalBuffer, MetalError> {
        let (vals, shape) = self.read_f32(name)?;
        if shape.len() != 3 {
            return Err(MetalError::Shape(format!(
                "expected 3D [C_out, C_in, K] tensor for '{name}', got {shape:?}"
            )));
        }
        let (c_out, c_in, k_size) = (shape[0], shape[1], shape[2]);
        let mut transposed = vec![0u16; c_out * k_size * c_in];
        for co in 0..c_out {
            for ci in 0..c_in {
                for k in 0..k_size {
                    let src = (co * c_in + ci) * k_size + k;
                    let dst = (co * k_size + k) * c_in + ci;
                    transposed[dst] = bf16::from_f32(vals[src]).to_bits();
                }
            }
        }
        let buf = ctx.buffer_from_slice(&transposed)?;
        residency.add_buffer(&buf);
        Ok(buf)
    }
}

/// GPU-resident 2D weight matrix in `BF16`, affine `Q8`, or affine `Q4` format.
#[derive(Debug)]
pub enum WeightMatrix {
    /// Native BF16 `[out_dim, in_dim]`.
    Bf16 {
        /// BF16 weights.
        weights: MetalBuffer,
        /// Output dimension `N`.
        out_dim: usize,
        /// Input dimension `K`.
        in_dim: usize,
    },
    /// Affine 8-bit group-64 quantized `[out_dim, in_dim]`.
    Q8 {
        /// U8 quantized weights.
        weights: MetalBuffer,
        /// BF16 per-group scales `[out_dim, ceil(in_dim/64)]`.
        scales: MetalBuffer,
        /// BF16 per-group min/zeros `[out_dim, ceil(in_dim/64)]`.
        zeros: MetalBuffer,
        /// Output dimension `N`.
        out_dim: usize,
        /// Input dimension `K`.
        in_dim: usize,
    },
    /// Affine 4-bit group-64 packed `[out_dim, ceil(in_dim/2)]`.
    Q4 {
        /// Packed nibble weights.
        weights: MetalBuffer,
        /// BF16 per-group scales.
        scales: MetalBuffer,
        /// BF16 per-group min/zeros.
        zeros: MetalBuffer,
        /// Output dimension `N`.
        out_dim: usize,
        /// Input dimension `K`.
        in_dim: usize,
    },
}

impl WeightMatrix {
    /// Output feature dimension `N`.
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. } | Self::Q8 { out_dim, .. } | Self::Q4 { out_dim, .. } => {
                *out_dim
            }
        }
    }

    /// Input feature dimension `K`.
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        match self {
            Self::Bf16 { in_dim, .. } | Self::Q8 { in_dim, .. } | Self::Q4 { in_dim, .. } => {
                *in_dim
            }
        }
    }
}
