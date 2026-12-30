//! Rowwise INT8 W8A8 quantization helpers, safetensors quantization metadata parser, and
//! `AdaLN-128` SVD modulation folding (`movieroll/scripts/quantize_int8.py`, `clade:DES-578` §4).

use std::{fs::File, io::Read, path::Path};

use faer::Mat;
use serde::{Deserialize, Serialize};

use crate::core::error::{MovieRollError, Result};

/// Safetensors `__metadata__.quantization` marker written by MovieRoll's offline INT8 converter.
pub const INT8_QUANTIZATION_TAG: &str = "int8_rowwise_w8a8";

/// Default AdaLN SVD basis rank matching `distilled/*-int8` (`128`).
pub const ADALN_DEFAULT_RANK: usize = 128;

/// Maximum safetensors JSON header size accepted (`64 MiB`) to prevent OOM on corrupt files.
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Weight precision format detected from a MovieRoll `model.safetensors` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantFormat {
    /// Standard FP32 checkpoint (e.g. released 33.29 GB `base` / `distilled` weights).
    Fp32,
    /// BF16 checkpoint.
    Bf16,
    /// Pre-quantized rowwise INT8 W8A8 (`distilled/t2v-int8` / `distilled/i2v-int8`, 5.70 GiB).
    Int8RowwiseW8A8,
}

/// Parsed safetensors metadata header describing quantization and AdaLN folding state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    /// Detected weight format.
    pub quant_format: QuantFormat,
    /// Present when `adaln_basis` is stored in the checkpoint (typically `Some(128)`).
    pub adaln_rank: Option<usize>,
    /// Number of tensors listed in the safetensors header.
    pub tensor_count: usize,
}

/// Reads only the JSON header of a `.safetensors` file (zero weight data read) to detect
/// [`QuantFormat`] and `adaln_rank` (sync loader, invoked from `spawn_blocking`).
///
/// # Errors
/// Returns [`MovieRollError::Io`] or [`MovieRollError::Weight`] if the header is truncated,
/// oversized, or malformed.
#[allow(clippy::disallowed_types)]
pub fn parse_safetensors_metadata(path: &Path) -> Result<CheckpointMetadata> {
    let mut file = File::open(path).map_err(|source| MovieRollError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(MovieRollError::Weight(format!(
            "invalid safetensors header length {header_len} in `{}`",
            path.display()
        )));
    }
    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| MovieRollError::Weight("safetensors header length overflow".to_owned()))?;
    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_val: serde_json::Value = serde_json::from_slice(&header_bytes)?;
    let obj = header_val.as_object().ok_or_else(|| {
        MovieRollError::Weight("safetensors header must be a JSON object".to_owned())
    })?;

    let meta = obj
        .get("__metadata__")
        .and_then(serde_json::Value::as_object);
    let quant_tag = meta
        .and_then(|m| m.get("quantization"))
        .and_then(serde_json::Value::as_str);
    let adaln_rank = meta
        .and_then(|m| m.get("adaln_rank"))
        .and_then(serde_json::Value::as_str)
        .and_then(|s| s.parse::<usize>().ok());

    let tensor_count = obj.keys().filter(|k| k.as_str() != "__metadata__").count();

    let quant_format = if quant_tag == Some(INT8_QUANTIZATION_TAG) {
        QuantFormat::Int8RowwiseW8A8
    } else {
        // Inspect the first double_blocks projection dtype to distinguish BF16 vs FP32.
        let mut inferred = QuantFormat::Fp32;
        for (k, v) in obj {
            if k.starts_with("double_blocks.")
                && k.ends_with(".weight")
                && let Some(dt) = v.get("dtype").and_then(serde_json::Value::as_str)
            {
                inferred = match dt {
                    "I8" => QuantFormat::Int8RowwiseW8A8,
                    "BF16" | "F16" => QuantFormat::Bf16,
                    _ => QuantFormat::Fp32,
                };
                break;
            }
        }
        inferred
    };

    Ok(CheckpointMetadata {
        quant_format,
        adaln_rank,
        tensor_count,
    })
}

/// Quantizes a `[rows, cols]` row-major `f32` matrix into symmetric rowwise `i8` + `f32` scales.
///
/// Each row `r` stores `scale[r] = max(abs(row)) / 127.0` (floored at `1e-12` for all-zero rows)
/// and `q[r, c] = round(x[r, c] / scale[r]).clamp(-127, 127)`.
///
/// # Errors
/// Returns [`MovieRollError::InvalidConfig`] if `data.len() != rows * cols`.
pub fn quantize_rowwise_i8(data: &[f32], rows: usize, cols: usize) -> Result<(Vec<i8>, Vec<f32>)> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| MovieRollError::InvalidConfig("matrix dimensions overflow".to_owned()))?;
    if data.len() != expected {
        return Err(MovieRollError::InvalidConfig(format!(
            "data length ({}) != rows * cols ({expected})",
            data.len()
        )));
    }
    let mut quantized = vec![0i8; expected];
    let mut scales = vec![0.0_f32; rows];
    for r in 0..rows {
        let start = r * cols;
        let end = start + cols;
        if let (Some(src), Some(dst), Some(scale_slot)) = (
            data.get(start..end),
            quantized.get_mut(start..end),
            scales.get_mut(r),
        ) {
            let max_abs =
                src.iter().fold(
                    0.0_f32,
                    |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc },
                );
            if max_abs <= 1e-12 {
                *scale_slot = 0.0;
                dst.fill(0);
            } else {
                let scale = max_abs / 127.0;
                *scale_slot = scale;
                let inv = 1.0 / scale;
                for (&v, q) in src.iter().zip(dst.iter_mut()) {
                    let rounded = (v * inv).round().clamp(-127.0, 127.0);
                    *q = rounded as i8;
                }
            }
        }
    }
    Ok((quantized, scales))
}

/// Dequantizes a rowwise `i8` matrix back to `f32`: `out[r, c] = q[r, c] as f32 * scales[r]`.
///
/// # Errors
/// Returns [`MovieRollError::InvalidConfig`] on dimension mismatch.
pub fn dequantize_rowwise_i8(
    quantized: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| MovieRollError::InvalidConfig("matrix dimensions overflow".to_owned()))?;
    if quantized.len() != expected || scales.len() != rows {
        return Err(MovieRollError::InvalidConfig(format!(
            "dequantize shape mismatch: q={}, scales={}, rows={rows}, cols={cols}",
            quantized.len(),
            scales.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for r in 0..rows {
        let start = r * cols;
        let end = start + cols;
        if let (Some(src), Some(dst), Some(&scale)) = (
            quantized.get(start..end),
            out.get_mut(start..end),
            scales.get(r),
        ) {
            for (&q, o) in src.iter().zip(dst.iter_mut()) {
                *o = f32::from(q) * scale;
            }
        }
    }
    Ok(out)
}

/// Sinusoidal timestep embedding matching `movieroll/models/transformers/modules/embed_layers.py`.
///
/// Produces `[timesteps.len(), dim]` row-major `f32` (`[cos(freqs), sin(freqs)]`, `max_period =
/// 10000`).
///
/// # Errors
/// Returns [`MovieRollError::InvalidConfig`] if `dim == 0` or `dim % 2 != 0`.
pub fn sinusoidal_timestep_embedding(timesteps: &[f32], dim: usize) -> Result<Vec<f32>> {
    if dim == 0 || !dim.is_multiple_of(2) {
        return Err(MovieRollError::InvalidConfig(format!(
            "timestep embedding dim must be positive even, got {dim}"
        )));
    }
    let half = dim / 2;
    let log_max_period = (10_000.0_f64).ln();
    let freqs: Vec<f64> = (0..half)
        .map(|i| (-log_max_period * (i as f64) / (half as f64)).exp())
        .collect();
    let mut out = Vec::with_capacity(timesteps.len() * dim);
    for &t in timesteps {
        let tf = f64::from(t);
        for &f in &freqs {
            out.push((tf * f).cos() as f32);
        }
        for &f in &freqs {
            out.push((tf * f).sin() as f32);
        }
    }
    Ok(out)
}

/// Orthonormal right-singular basis `V_r^T` (`[rank, hidden_size]`) for `AdaLN-128` folding.
#[derive(Debug, Clone)]
pub struct AdaLnBasis {
    /// Folded basis rank (e.g. `128`).
    pub rank: usize,
    /// Original hidden dimension (`2048`).
    pub hidden_size: usize,
    /// Row-major `f32` basis matrix of shape `[rank, hidden_size]`.
    pub basis: Vec<f32>,
}

/// Computes the top-`rank` right singular vectors (`Vh[:rank]`) of a `[num_samples, hidden_size]`
/// matrix of post-SiLU timestep features using pure-Rust `faer` thin SVD.
///
/// Mirrors `movieroll/scripts/quantize_int8.py::_adaln_basis`.
///
/// # Errors
/// Returns [`MovieRollError::InvalidConfig`] if `rank` is out of range or `features` shape
/// mismatches.
pub fn compute_adaln_basis_svd(
    features: &[f32],
    num_samples: usize,
    hidden_size: usize,
    rank: usize,
) -> Result<AdaLnBasis> {
    let expected = num_samples
        .checked_mul(hidden_size)
        .ok_or_else(|| MovieRollError::InvalidConfig("feature dimensions overflow".to_owned()))?;
    if features.len() != expected {
        return Err(MovieRollError::InvalidConfig(format!(
            "features length ({}) != num_samples * hidden_size ({expected})",
            features.len()
        )));
    }
    let max_rank = num_samples.min(hidden_size);
    if rank == 0 || rank > max_rank {
        return Err(MovieRollError::InvalidConfig(format!(
            "adaln_rank ({rank}) must be within 1..={max_rank}"
        )));
    }

    let mat = Mat::<f64>::from_fn(num_samples, hidden_size, |r, c| {
        f64::from(features.get(r * hidden_size + c).copied().unwrap_or(0.0))
    });
    let svd = mat
        .thin_svd()
        .map_err(|err| MovieRollError::Weight(format!("AdaLN SVD failed to converge: {err:?}")))?;
    let v = svd.V(); // shape [hidden_size, max_rank], columns are right singular vectors

    let mut basis = Vec::with_capacity(rank * hidden_size);
    for r in 0..rank {
        for c in 0..hidden_size {
            basis.push(v[(c, r)] as f32);
        }
    }
    Ok(AdaLnBasis {
        rank,
        hidden_size,
        basis,
    })
}

/// Folds a full modulation linear weight `W [out_features, hidden_size]` onto `basis` (`[rank,
/// hidden_size]`): `W_folded [out_features, rank] = W @ basis^T`.
///
/// # Errors
/// Returns [`MovieRollError::InvalidConfig`] on shape mismatch.
pub fn fold_adaln_linear(
    weight: &[f32],
    out_features: usize,
    basis: &AdaLnBasis,
) -> Result<Vec<f32>> {
    let h = basis.hidden_size;
    let r = basis.rank;
    let expected = out_features
        .checked_mul(h)
        .ok_or_else(|| MovieRollError::InvalidConfig("weight dimensions overflow".to_owned()))?;
    if weight.len() != expected {
        return Err(MovieRollError::InvalidConfig(format!(
            "weight length ({}) != out_features * hidden_size ({expected})",
            weight.len()
        )));
    }
    let mut folded = vec![0.0_f32; out_features * r];
    for o in 0..out_features {
        let w_row = weight.get(o * h..(o + 1) * h).ok_or_else(|| {
            MovieRollError::Invariant("weight row slice out of bounds".to_owned())
        })?;
        for k in 0..r {
            let b_row = basis.basis.get(k * h..(k + 1) * h).ok_or_else(|| {
                MovieRollError::Invariant("basis row slice out of bounds".to_owned())
            })?;
            let mut acc = 0.0_f64;
            for (&w, &b) in w_row.iter().zip(b_row.iter()) {
                acc += f64::from(w) * f64::from(b);
            }
            if let Some(dst) = folded.get_mut(o * r + k) {
                *dst = acc as f32;
            }
        }
    }
    Ok(folded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rowwise_i8_roundtrip_accuracy() {
        let rows = 4;
        let cols = 16;
        let data: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) - 32.0) * 0.13)
            .collect();
        let quant = quantize_rowwise_i8(&data, rows, cols);
        assert!(quant.is_ok());
        let (q, s) = quant.unwrap_or_default();
        let recon = dequantize_rowwise_i8(&q, &s, rows, cols);
        assert!(recon.is_ok());
        let recon = recon.unwrap_or_default();
        for (&orig, &rec) in data.iter().zip(recon.iter()) {
            assert!((orig - rec).abs() < 0.05, "orig={orig}, rec={rec}");
        }
    }

    #[test]
    fn test_adaln_svd_folding_preserves_low_rank_timestep_manifold() {
        // Mirror `time_in.mlp`: project a low-dimensional sinusoidal embedding (d_in=8)
        // smoothly into a wider hidden space (hidden=64), then fold onto rank=16.
        let num_samples = 65;
        let d_in = 8;
        let hidden = 64;
        let out_dim = 24;
        let rank = 16;
        let ts: Vec<f32> = (0..num_samples)
            .map(|i| (i as f32) * (1000.0 / ((num_samples - 1) as f32)))
            .collect();
        let emb = sinusoidal_timestep_embedding(&ts, d_in);
        assert!(emb.is_ok());
        let emb = emb.unwrap_or_default();

        // Linear lift d_in -> hidden followed by SiLU (smooth rank-bounded manifold in R^64).
        let mut features = vec![0.0_f32; num_samples * hidden];
        for s in 0..num_samples {
            for h in 0..hidden {
                let mut acc = 0.0_f32;
                for k in 0..d_in {
                    let w = (((h * 31 + k * 13) % 29) as f32 - 14.0) * 0.05;
                    acc += emb[s * d_in + k] * w;
                }
                features[s * hidden + h] = acc / (1.0 + (-acc).exp());
            }
        }

        let basis = compute_adaln_basis_svd(&features, num_samples, hidden, rank);
        assert!(basis.is_ok());
        let basis = basis.unwrap_or_else(|_| unreachable!());

        let weight: Vec<f32> = (0..(out_dim * hidden))
            .map(|i| (((i * 17) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let folded = fold_adaln_linear(&weight, out_dim, &basis);
        assert!(folded.is_ok());
        let folded = folded.unwrap_or_default();

        // Check reconstruction error on a sample point: W @ x vs W_folded @ (basis @ x)
        let sample_idx = 32;
        let x = &features[sample_idx * hidden..(sample_idx + 1) * hidden];
        let mut z = vec![0.0_f32; rank];
        for r in 0..rank {
            let mut acc = 0.0_f32;
            for c in 0..hidden {
                acc += basis.basis[r * hidden + c] * x[c];
            }
            z[r] = acc;
        }
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for o in 0..out_dim {
            let mut y_ref = 0.0_f32;
            for c in 0..hidden {
                y_ref += weight[o * hidden + c] * x[c];
            }
            let mut y_fold = 0.0_f32;
            for r in 0..rank {
                y_fold += folded[o * rank + r] * z[r];
            }
            err_sq += f64::from(y_ref - y_fold).powi(2);
            ref_sq += f64::from(y_ref).powi(2);
        }
        let rel_err = (err_sq / ref_sq.max(1e-12)).sqrt();
        assert!(
            rel_err < 1e-3,
            "AdaLN SVD relative error too high: {rel_err}"
        );
    }
}
