//! Cross-backend numerical parity metrics, tolerance presets, central finite-difference gradient
//! checker, and PyTorch Differential Oracle JSON golden schema (`clade:DES-497`, M0-PR3).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Comprehensive numerical agreement statistics between an actual backend output and a
/// high-precision reference tensor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParityMetrics {
    /// Element count compared.
    pub count: usize,
    /// Maximum elementwise absolute difference `max_i |a_i - r_i|`.
    pub max_abs_err: f64,
    /// Mean elementwise absolute difference.
    pub mean_abs_err: f64,
    /// Root-mean-square error.
    pub rmse: f64,
    /// Relative L2 error `||a - r||_2 / max(||r||_2, 1e-12)`.
    pub relative_l2_err: f64,
    /// Cosine similarity `dot(a, r) / (||a||_2 * ||r||_2)` (`1.0` when both vectors are zero).
    pub cosine_sim: f64,
}

/// Pass/fail thresholds for numerical parity verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParityTolerance {
    /// Upper bound on `max_abs_err`.
    pub max_abs_err: f64,
    /// Lower bound on `cosine_sim`.
    pub min_cosine_sim: f64,
    /// Optional upper bound on `relative_l2_err`.
    pub max_relative_l2: Option<f64>,
}

impl ParityTolerance {
    /// Strict FP32 parity against FP64 / PyTorch FP32 references.
    pub const FP32_STRICT: Self = Self {
        max_abs_err: 1e-4,
        min_cosine_sim: 0.999_95,
        max_relative_l2: Some(1e-4),
    };

    /// Standard BF16 training forward/backward parity against FP64 / PyTorch references.
    pub const BF16_TRAIN: Self = Self {
        max_abs_err: 5e-2,
        min_cosine_sim: 0.995,
        max_relative_l2: Some(5e-2),
    };

    /// Standard FP16 training forward/backward parity.
    pub const FP16_TRAIN: Self = Self {
        max_abs_err: 2e-2,
        min_cosine_sim: 0.998,
        max_relative_l2: Some(2e-2),
    };

    /// 8-bit affine quantization parity.
    pub const Q8_QUANT: Self = Self {
        max_abs_err: 1e-1,
        min_cosine_sim: 0.999,
        max_relative_l2: Some(5e-2),
    };

    /// 4-bit affine quantization parity.
    pub const Q4_QUANT: Self = Self {
        max_abs_err: 5e-1,
        min_cosine_sim: 0.985,
        max_relative_l2: Some(2e-1),
    };
}

/// Computes [`ParityMetrics`] between `actual` and `reference` slices in FP64.
///
/// # Errors
///
/// Returns an error if lengths differ or any element is non-finite (`NaN`/`Inf`).
#[allow(clippy::cast_precision_loss)]
pub fn compute_parity_metrics(actual: &[f32], reference: &[f32]) -> Result<ParityMetrics> {
    ensure!(
        actual.len() == reference.len(),
        "parity slice length mismatch: actual={}, reference={}",
        actual.len(),
        reference.len()
    );
    if actual.is_empty() {
        return Ok(ParityMetrics {
            count: 0,
            max_abs_err: 0.0,
            mean_abs_err: 0.0,
            rmse: 0.0,
            relative_l2_err: 0.0,
            cosine_sim: 1.0,
        });
    }

    let mut max_abs = 0.0_f64;
    let mut sum_abs = 0.0_f64;
    let mut sum_sq_err = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_a_sq = 0.0_f64;
    let mut norm_r_sq = 0.0_f64;

    for (i, (&a, &r)) in actual.iter().zip(reference).enumerate() {
        if !a.is_finite() || !r.is_finite() {
            bail!("non-finite value at index {i}: actual={a}, reference={r}");
        }
        let af = f64::from(a);
        let rf = f64::from(r);
        let diff = (af - rf).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += diff;
        sum_sq_err += diff * diff;
        dot += af * rf;
        norm_a_sq += af * af;
        norm_r_sq += rf * rf;
    }

    let n = actual.len() as f64;
    let norm_a = norm_a_sq.sqrt();
    let norm_r = norm_r_sq.sqrt();
    let cosine_sim = if norm_a < 1e-12 && norm_r < 1e-12 {
        1.0
    } else if norm_a < 1e-12 || norm_r < 1e-12 {
        0.0
    } else {
        (dot / (norm_a * norm_r)).clamp(-1.0, 1.0)
    };
    let relative_l2_err = if norm_r < 1e-12 {
        sum_sq_err.sqrt()
    } else {
        sum_sq_err.sqrt() / norm_r
    };

    Ok(ParityMetrics {
        count: actual.len(),
        max_abs_err: max_abs,
        mean_abs_err: sum_abs / n,
        rmse: (sum_sq_err / n).sqrt(),
        relative_l2_err,
        cosine_sim,
    })
}

/// Asserts that `actual` agrees with `reference` within `tol`, returning computed metrics.
///
/// # Errors
///
/// Returns a detailed diagnostic error if any tolerance threshold is violated.
pub fn assert_parity(
    label: &str,
    actual: &[f32],
    reference: &[f32],
    tol: ParityTolerance,
) -> Result<ParityMetrics> {
    let m = compute_parity_metrics(actual, reference)?;
    if m.max_abs_err > tol.max_abs_err {
        bail!(
            "[{label}] max_abs_err {:.3e} > tol {:.3e} (cos={:.6}, rel_l2={:.3e})",
            m.max_abs_err,
            tol.max_abs_err,
            m.cosine_sim,
            m.relative_l2_err
        );
    }
    if m.cosine_sim < tol.min_cosine_sim {
        bail!(
            "[{label}] cosine_sim {:.6} < tol {:.6} (max_abs={:.3e}, rel_l2={:.3e})",
            m.cosine_sim,
            tol.min_cosine_sim,
            m.max_abs_err,
            m.relative_l2_err
        );
    }
    if let Some(max_rel) = tol.max_relative_l2
        && m.relative_l2_err > max_rel
    {
        bail!(
            "[{label}] relative_l2_err {:.3e} > tol {:.3e} (max_abs={:.3e}, cos={:.6})",
            m.relative_l2_err,
            max_rel,
            m.max_abs_err,
            m.cosine_sim
        );
    }
    Ok(m)
}

/// Computes central finite-difference numerical gradient `dL/dx_i = (f(x + eps e_i) - f(x - eps
/// e_i)) / (2 * eps)` for sampled indices `indices` (reusable across every op & autograd layer).
#[allow(clippy::cast_possible_truncation)]
pub fn central_finite_diff(
    x: &mut [f64],
    indices: &[usize],
    eps: f64,
    mut eval_loss: impl FnMut(&[f64]) -> f64,
) -> Vec<f32> {
    let mut grads = Vec::with_capacity(indices.len());
    for &idx in indices {
        let orig = x[idx];
        x[idx] = orig + eps;
        let lp = eval_loss(x);
        x[idx] = orig - eps;
        let lm = eval_loss(x);
        x[idx] = orig;
        grads.push(((lp - lm) / (2.0 * eps)) as f32);
    }
    grads
}

/// One serialized tensor inside a PyTorch Differential Oracle golden file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GoldenTensor {
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Data type tag (`"f32"`, `"bf16"`, `"f16"`, `"i32"`, `"u32"`).
    pub dtype: String,
    /// Row-major flattened FP32 values.
    pub data: Vec<f32>,
}

/// One differential oracle test case generated by `benchmarks/pytorch_parity_oracle.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GoldenCase {
    /// Unique test case name (e.g. `"rmsnorm_bwd_bf16"`, `"qwen3_full_step"`).
    pub name: String,
    /// Operation or architecture family.
    pub op: String,
    /// Arbitrary scalar metadata (`eps`, `scale`, `lr`, ...).
    #[serde(default)]
    pub attrs: BTreeMap<String, serde_json::Value>,
    /// Named input tensors.
    pub inputs: BTreeMap<String, GoldenTensor>,
    /// Named reference output and gradient tensors produced by PyTorch FP64/FP32 autograd.
    pub expected: BTreeMap<String, GoldenTensor>,
}

/// Top-level JSON suite emitted by `benchmarks/pytorch_parity_oracle.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GoldenSuite {
    /// Schema version (`1`).
    pub version: u32,
    /// Generator metadata (PyTorch version, device, dtype).
    pub generator: String,
    /// Test cases keyed by name.
    pub cases: BTreeMap<String, GoldenCase>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_compute_parity_metrics_and_central_finite_diff() {
        let r = vec![1.0_f32, -2.0, 3.0, 4.0];
        let a = vec![1.000_01_f32, -2.000_01, 3.000_01, 4.000_01];
        let m = assert_parity("exact_close", &a, &r, ParityTolerance::FP32_STRICT).unwrap();
        assert!(m.cosine_sim > 0.999_999);

        let mut x = vec![1.5_f64, -0.7, 2.3];
        // f(x) = sum_i x_i^3 => df/dx_i = 3 * x_i^2
        let fd = central_finite_diff(&mut x, &[0, 1, 2], 1e-6, |v| {
            v.iter().map(|&t| t * t * t).sum()
        });
        let analytic: Vec<f32> = x.iter().map(|&t| (3.0 * t * t) as f32).collect();
        let _ = assert_parity("cubic_fd", &fd, &analytic, ParityTolerance::FP32_STRICT).unwrap();
    }
}
