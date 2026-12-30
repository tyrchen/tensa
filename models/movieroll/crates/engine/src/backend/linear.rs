//! Quantized (`INT8 W8A8` / `W8A16`), `AdaLN-128` low-rank, and dense `BF16`/`F32` linear
//! layers plus normalized modulation kernels (`clade:DES-578` §4).

use crate::core::{
    error::{MovieRollError, Result},
    quant::{AdaLnBasis, fold_adaln_linear, quantize_rowwise_i8},
};

/// Underlying weight representation for a [`MovieRollLinear`] projection.
#[derive(Debug, Clone)]
pub enum WeightStorage {
    /// Dense row-major `f32` weights of shape `[out_features, in_features]`.
    DenseF32(Vec<f32>),
    /// Rowwise symmetric INT8 weights (`[out_features, in_features]`) with per-row `f32` scales.
    Int8Rowwise {
        /// Signed 8-bit quantized weights (`out_features * in_features`).
        weight: Vec<i8>,
        /// Per-output-row dequantization scales (`out_features`).
        scales: Vec<f32>,
    },
}

/// Linear layer supporting dense FP32/BF16 weights and MovieRoll's rowwise `INT8` format.
#[derive(Debug, Clone)]
pub struct MovieRollLinear {
    /// Output feature dimension (`N`).
    pub out_features: usize,
    /// Input feature dimension (`K`).
    pub in_features: usize,
    /// Weight storage (`DenseF32` or `Int8Rowwise`).
    pub storage: WeightStorage,
    /// Optional additive bias of length `out_features`.
    pub bias: Option<Vec<f32>>,
}

impl MovieRollLinear {
    /// Constructs a dense `f32` linear layer.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] on shape mismatch.
    pub fn new_dense(
        out_features: usize,
        in_features: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| MovieRollError::InvalidConfig("linear shape overflow".to_owned()))?;
        if weight.len() != expected {
            return Err(MovieRollError::InvalidConfig(format!(
                "linear weight length ({}) != {out_features} * {in_features}",
                weight.len()
            )));
        }
        if let Some(ref b) = bias
            && b.len() != out_features
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "linear bias length ({}) != {out_features}",
                b.len()
            )));
        }
        Ok(Self {
            out_features,
            in_features,
            storage: WeightStorage::DenseF32(weight),
            bias,
        })
    }

    /// Constructs a rowwise INT8 linear layer (`distilled/*-int8` format).
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] on shape mismatch.
    pub fn new_int8(
        out_features: usize,
        in_features: usize,
        weight: Vec<i8>,
        scales: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| MovieRollError::InvalidConfig("linear shape overflow".to_owned()))?;
        if weight.len() != expected || scales.len() != out_features {
            return Err(MovieRollError::InvalidConfig(format!(
                "int8 linear mismatch: w={}, scales={}, shape=[{out_features}, {in_features}]",
                weight.len(),
                scales.len()
            )));
        }
        if let Some(ref b) = bias
            && b.len() != out_features
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "linear bias length ({}) != {out_features}",
                b.len()
            )));
        }
        Ok(Self {
            out_features,
            in_features,
            storage: WeightStorage::Int8Rowwise { weight, scales },
            bias,
        })
    }

    /// Quantizes a dense layer into [`WeightStorage::Int8Rowwise`] in place.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if quantization fails.
    pub fn into_int8(self) -> Result<Self> {
        match self.storage {
            WeightStorage::Int8Rowwise { .. } => Ok(self),
            WeightStorage::DenseF32(ref w) => {
                let (q, scales) = quantize_rowwise_i8(w, self.out_features, self.in_features)?;
                Self::new_int8(self.out_features, self.in_features, q, scales, self.bias)
            }
        }
    }

    /// Folds an AdaLN modulation projection `[out_features, hidden]` onto `basis` (`[rank,
    /// hidden]`) yielding a `[out_features, rank]` dense layer.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if dimensions do not match `basis`.
    pub fn fold_with_adaln_basis(&self, basis: &AdaLnBasis) -> Result<Self> {
        if self.in_features != basis.hidden_size {
            return Err(MovieRollError::InvalidConfig(format!(
                "AdaLN fold expected in_features={}, got {}",
                basis.hidden_size, self.in_features
            )));
        }
        let dense = match &self.storage {
            WeightStorage::DenseF32(w) => w.clone(),
            WeightStorage::Int8Rowwise { weight, scales } => crate::core::dequantize_rowwise_i8(
                weight,
                scales,
                self.out_features,
                self.in_features,
            )?,
        };
        let folded = fold_adaln_linear(&dense, self.out_features, basis)?;
        Self::new_dense(self.out_features, basis.rank, folded, self.bias.clone())
    }

    /// Executes `Y = X @ W^T + bias` for row-major input `x` of shape `[rows, in_features]`.
    ///
    /// For [`WeightStorage::Int8Rowwise`], runs symmetric rowwise W8A8 integer dot products with
    /// per-row `act_scale * w_scale` dequantization (matching MovieRoll's `INT8Linear`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `x.len() != rows * in_features`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let expected_in = rows
            .checked_mul(self.in_features)
            .ok_or_else(|| MovieRollError::Invariant("linear input size overflow".to_owned()))?;
        if x.len() != expected_in {
            return Err(MovieRollError::Invariant(format!(
                "linear input length ({}) != rows ({rows}) * in_features ({})",
                x.len(),
                self.in_features
            )));
        }
        let out_len = rows
            .checked_mul(self.out_features)
            .ok_or_else(|| MovieRollError::Invariant("linear output size overflow".to_owned()))?;
        let mut out = vec![0.0_f32; out_len];

        match &self.storage {
            WeightStorage::DenseF32(w) => {
                for r in 0..rows {
                    let x_row = x
                        .get(r * self.in_features..(r + 1) * self.in_features)
                        .ok_or_else(|| MovieRollError::Invariant("x row OOB".to_owned()))?;
                    for o in 0..self.out_features {
                        let w_row = w
                            .get(o * self.in_features..(o + 1) * self.in_features)
                            .ok_or_else(|| MovieRollError::Invariant("w row OOB".to_owned()))?;
                        let mut acc = self
                            .bias
                            .as_ref()
                            .and_then(|b| b.get(o).copied())
                            .unwrap_or(0.0);
                        for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                            acc += xv * wv;
                        }
                        if let Some(dst) = out.get_mut(r * self.out_features + o) {
                            *dst = acc;
                        }
                    }
                }
            }
            WeightStorage::Int8Rowwise { weight, scales } => {
                let (x_q, x_scales) = quantize_rowwise_i8(x, rows, self.in_features)?;
                for r in 0..rows {
                    let x_row = x_q
                        .get(r * self.in_features..(r + 1) * self.in_features)
                        .ok_or_else(|| MovieRollError::Invariant("x_q row OOB".to_owned()))?;
                    let xs = x_scales.get(r).copied().unwrap_or(0.0);
                    for o in 0..self.out_features {
                        let w_row = weight
                            .get(o * self.in_features..(o + 1) * self.in_features)
                            .ok_or_else(|| MovieRollError::Invariant("w_q row OOB".to_owned()))?;
                        let ws = scales.get(o).copied().unwrap_or(0.0);
                        let mut acc_i32 = 0i32;
                        for (&xq, &wq) in x_row.iter().zip(w_row.iter()) {
                            acc_i32 += i32::from(xq) * i32::from(wq);
                        }
                        let bias = self
                            .bias
                            .as_ref()
                            .and_then(|b| b.get(o).copied())
                            .unwrap_or(0.0);
                        if let Some(dst) = out.get_mut(r * self.out_features + o) {
                            *dst = (acc_i32 as f32) * (xs * ws) + bias;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Approximate weight storage footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let w_bytes = match &self.storage {
            WeightStorage::DenseF32(w) => w.len() * std::mem::size_of::<f32>(),
            WeightStorage::Int8Rowwise { weight, scales } => {
                weight.len() + scales.len() * std::mem::size_of::<f32>()
            }
        };
        let b_bytes = self
            .bias
            .as_ref()
            .map_or(0, |b| b.len() * std::mem::size_of::<f32>());
        w_bytes + b_bytes
    }
}

/// Element-wise SiLU activation `x / (1 + exp(-x))`.
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Tanh-approximated GELU matching PyTorch `nn.GELU(approximate="tanh")`.
#[must_use]
pub fn gelu_tanh(x: f32) -> f32 {
    let k = (2.0_f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}

/// LayerNorm without affine weight/bias (`eps = 1e-6`) over `[rows, dim]`.
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] if `x.len() != rows * dim` or `dim == 0`.
pub fn layer_norm_no_affine(x: &[f32], rows: usize, dim: usize, eps: f32) -> Result<Vec<f32>> {
    if dim == 0 || x.len() != rows * dim {
        return Err(MovieRollError::Invariant(format!(
            "layer_norm shape mismatch: len={}, rows={rows}, dim={dim}",
            x.len()
        )));
    }
    let mut out = vec![0.0_f32; x.len()];
    let inv_dim = 1.0 / (dim as f32);
    for r in 0..rows {
        let start = r * dim;
        let end = start + dim;
        if let (Some(src), Some(dst)) = (x.get(start..end), out.get_mut(start..end)) {
            let mean: f32 = src.iter().sum::<f32>() * inv_dim;
            let var: f32 = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_dim;
            let inv_std = 1.0 / (var + eps).sqrt();
            for (&v, o) in src.iter().zip(dst.iter_mut()) {
                *o = (v - mean) * inv_std;
            }
        }
    }
    Ok(out)
}

/// LayerNorm with affine `weight` and optional `bias` over `[rows, dim]`.
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] on shape mismatch.
pub fn layer_norm_affine(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) -> Result<Vec<f32>> {
    if weight.len() != dim || bias.is_some_and(|b| b.len() != dim) {
        return Err(MovieRollError::Invariant(
            "layer_norm_affine parameter length mismatch".to_owned(),
        ));
    }
    let mut out = layer_norm_no_affine(x, rows, dim, eps)?;
    for r in 0..rows {
        if let Some(row) = out.get_mut(r * dim..(r + 1) * dim) {
            for (d, val) in row.iter_mut().enumerate() {
                let w = weight.get(d).copied().unwrap_or(1.0);
                let b = bias.and_then(|bs| bs.get(d).copied()).unwrap_or(0.0);
                *val = *val * w + b;
            }
        }
    }
    Ok(out)
}

/// RMSNorm over `[rows, dim]` in FP32 (`x * rsqrt(mean(x^2) + eps) * weight`).
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] on shape mismatch.
pub fn rms_norm(x: &[f32], rows: usize, dim: usize, weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    if dim == 0 || x.len() != rows * dim || weight.len() != dim {
        return Err(MovieRollError::Invariant(format!(
            "rms_norm shape mismatch: len={}, rows={rows}, dim={dim}, w={}",
            x.len(),
            weight.len()
        )));
    }
    let mut out = vec![0.0_f32; x.len()];
    let inv_dim = 1.0 / (dim as f32);
    for r in 0..rows {
        let start = r * dim;
        let end = start + dim;
        if let (Some(src), Some(dst)) = (x.get(start..end), out.get_mut(start..end)) {
            let ms: f32 = src.iter().map(|&v| v * v).sum::<f32>() * inv_dim;
            let inv_rms = 1.0 / (ms + eps).sqrt();
            for ((&v, &w), o) in src.iter().zip(weight.iter()).zip(dst.iter_mut()) {
                *o = v * inv_rms * w;
            }
        }
    }
    Ok(out)
}

/// Applies per-frame AdaLN modulation: `norm(x) * (1 + scale[frame]) + shift[frame]`.
///
/// `tokens_per_frame` maps each token row `r` to its modulation frame `r / tokens_per_frame`
/// (pass `tokens_per_frame = rows` when all rows share one frame modulation, e.g. text tokens).
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] on shape mismatch.
pub fn adaln_modulate(
    x: &[f32],
    rows: usize,
    dim: usize,
    tokens_per_frame: usize,
    shift: &[f32],
    scale: &[f32],
) -> Result<Vec<f32>> {
    if tokens_per_frame == 0 || !rows.is_multiple_of(tokens_per_frame) {
        return Err(MovieRollError::Invariant(format!(
            "rows ({rows}) must be divisible by tokens_per_frame ({tokens_per_frame})"
        )));
    }
    let frames = rows / tokens_per_frame;
    if shift.len() != frames * dim || scale.len() != frames * dim {
        return Err(MovieRollError::Invariant(format!(
            "shift/scale length mismatch for {frames} frames of dim {dim}"
        )));
    }
    let mut out = layer_norm_no_affine(x, rows, dim, 1e-6)?;
    for r in 0..rows {
        let f = r / tokens_per_frame;
        if let (Some(row), Some(sh), Some(sc)) = (
            out.get_mut(r * dim..(r + 1) * dim),
            shift.get(f * dim..(f + 1) * dim),
            scale.get(f * dim..(f + 1) * dim),
        ) {
            for ((v, &s_val), &sh_val) in row.iter_mut().zip(sc.iter()).zip(sh.iter()) {
                *v = *v * (1.0 + s_val) + sh_val;
            }
        }
    }
    Ok(out)
}

/// Applies per-frame gated residual addition: `residual + update * gate[frame]`.
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] on shape mismatch.
pub fn apply_gated_residual(
    residual: &[f32],
    update: &[f32],
    rows: usize,
    dim: usize,
    tokens_per_frame: usize,
    gate: &[f32],
) -> Result<Vec<f32>> {
    if residual.len() != rows * dim
        || update.len() != rows * dim
        || tokens_per_frame == 0
        || !rows.is_multiple_of(tokens_per_frame)
    {
        return Err(MovieRollError::Invariant(
            "gated residual shape mismatch".to_owned(),
        ));
    }
    let frames = rows / tokens_per_frame;
    if gate.len() != frames * dim {
        return Err(MovieRollError::Invariant(format!(
            "gate length ({}) != frames ({frames}) * dim ({dim})",
            gate.len()
        )));
    }
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let f = r / tokens_per_frame;
        if let (Some(res_row), Some(upd_row), Some(g_row), Some(dst_row)) = (
            residual.get(r * dim..(r + 1) * dim),
            update.get(r * dim..(r + 1) * dim),
            gate.get(f * dim..(f + 1) * dim),
            out.get_mut(r * dim..(r + 1) * dim),
        ) {
            for (((&res, &upd), &g), dst) in res_row
                .iter()
                .zip(upd_row.iter())
                .zip(g_row.iter())
                .zip(dst_row.iter_mut())
            {
                *dst = res + upd * g;
            }
        }
    }
    Ok(out)
}
