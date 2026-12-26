//! Standard PyTorch weight initializers backed by Tensa's deterministic Philox-4x32-10 PRNG
//! (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use tensa_core::DType;
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

use crate::error::Result;

/// Computes `(fan_in, fan_out)` for 2D+ linear / conv weight tensors.
#[must_use]
pub fn fan_in_fan_out(dims: &[usize]) -> (usize, usize) {
    match dims {
        [] => (1, 1),
        [a] => (*a, *a),
        [out_f, in_f] => (*in_f, *out_f),
        [out_c, in_c, rest @ ..] => {
            let rf: usize = rest.iter().product::<usize>().max(1);
            (in_c * rf, out_c * rf)
        }
    }
}

/// Glorot / Xavier uniform initialization `U(-a, a)` where `a = gain * sqrt(6 / (fan_in +
/// fan_out))`.
///
/// # Errors
/// Propagates device allocation / RNG errors.
pub fn xavier_uniform<B: PrimBackend>(
    dev: &Device<B>,
    shape: impl Into<Shape>,
    gain: f32,
) -> Result<Tensor<B>> {
    let shape = shape.into();
    let (fi, fo) = fan_in_fan_out(shape.dims());
    let bound = gain * (6.0_f32 / ((fi + fo).max(1) as f32)).sqrt();
    Ok(Tensor::rand_range(dev, shape, -bound, bound)?)
}

/// Glorot / Xavier normal initialization `N(0, std^2)` where `std = gain * sqrt(2 / (fan_in +
/// fan_out))`.
///
/// # Errors
/// Propagates device allocation / RNG errors.
pub fn xavier_normal<B: PrimBackend>(
    dev: &Device<B>,
    shape: impl Into<Shape>,
    gain: f32,
) -> Result<Tensor<B>> {
    let shape = shape.into();
    let (fi, fo) = fan_in_fan_out(shape.dims());
    let std = gain * (2.0_f32 / ((fi + fo).max(1) as f32)).sqrt();
    Ok(Tensor::randn_scaled(dev, shape, 0.0, std)?)
}

/// Kaiming / He uniform initialization (`fan_in`, ReLU/LeakyReLU slope `a`).
///
/// # Errors
/// Propagates device allocation / RNG errors.
pub fn kaiming_uniform<B: PrimBackend>(
    dev: &Device<B>,
    shape: impl Into<Shape>,
    negative_slope: f32,
) -> Result<Tensor<B>> {
    let shape = shape.into();
    let (fi, _) = fan_in_fan_out(shape.dims());
    let gain = (2.0_f32 / (1.0 + negative_slope * negative_slope)).sqrt();
    let std = gain / (fi.max(1) as f32).sqrt();
    let bound = 3.0_f32.sqrt() * std;
    Ok(Tensor::rand_range(dev, shape, -bound, bound)?)
}

/// Kaiming / He normal initialization (`fan_in`, ReLU/LeakyReLU slope `a`).
///
/// # Errors
/// Propagates device allocation / RNG errors.
pub fn kaiming_normal<B: PrimBackend>(
    dev: &Device<B>,
    shape: impl Into<Shape>,
    negative_slope: f32,
) -> Result<Tensor<B>> {
    let shape = shape.into();
    let (fi, _) = fan_in_fan_out(shape.dims());
    let gain = (2.0_f32 / (1.0 + negative_slope * negative_slope)).sqrt();
    let std = gain / (fi.max(1) as f32).sqrt();
    Ok(Tensor::randn_scaled(dev, shape, 0.0, std)?)
}

/// Truncated normal initialization clamped to `[mean - 2*std, mean + 2*std]` (ViT / DiT / GPT-2).
///
/// # Errors
/// Propagates device allocation / RNG errors.
pub fn trunc_normal<B: PrimBackend>(
    dev: &Device<B>,
    shape: impl Into<Shape>,
    mean: f32,
    std: f32,
) -> Result<Tensor<B>> {
    let raw = Tensor::randn_scaled(dev, shape, mean, std)?;
    Ok(raw.clamp(mean - 2.0 * std, mean + 2.0 * std)?)
}

/// Orthogonal matrix initialization (Modified Gram-Schmidt QR on flattened `[rows, cols]`) scaled
/// by `gain`.
///
/// # Errors
/// Propagates device allocation / RNG errors.
pub fn orthogonal<B: PrimBackend>(
    dev: &Device<B>,
    shape: impl Into<Shape>,
    gain: f32,
) -> Result<Tensor<B>> {
    let shape = shape.into();
    let rows = *shape.dims().first().unwrap_or(&1);
    let cols = shape.numel() / rows.max(1);
    let raw = Tensor::randn(dev, [rows, cols])?.to_vec_f32()?;
    let (m, n, transposed) = if rows < cols {
        (cols, rows, true)
    } else {
        (rows, cols, false)
    };
    // Build column-major columns of size `m`, count `n` (with m >= n)
    let mut cols_mat = vec![vec![0.0_f64; m]; n];
    for r in 0..rows {
        for c in 0..cols {
            let v = f64::from(raw[r * cols + c]);
            if transposed {
                cols_mat[r][c] = v;
            } else {
                cols_mat[c][r] = v;
            }
        }
    }
    // Modified Gram-Schmidt orthonormalization
    for j in 0..n {
        for k in 0..j {
            let dot: f64 = cols_mat[j]
                .iter()
                .zip(&cols_mat[k])
                .map(|(&a, &b)| a * b)
                .sum();
            for i in 0..m {
                cols_mat[j][i] -= dot * cols_mat[k][i];
            }
        }
        let norm = cols_mat[j]
            .iter()
            .map(|&v| v * v)
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        for v in &mut cols_mat[j] {
            *v /= norm;
        }
    }
    let gain_f64 = f64::from(gain);
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let val = if transposed {
                cols_mat[r][c]
            } else {
                cols_mat[c][r]
            };
            out[r * cols + c] = (val * gain_f64) as f32;
        }
    }
    Ok(Tensor::from_slice_f32(dev, &out, shape)?)
}

/// Constant zeros `F32` initializer.
///
/// # Errors
/// Propagates allocation errors.
pub fn zeros<B: PrimBackend>(dev: &Device<B>, shape: impl Into<Shape>) -> Result<Tensor<B>> {
    Ok(Tensor::zeros(dev, shape, DType::F32)?)
}

/// Constant ones `F32` initializer.
///
/// # Errors
/// Propagates allocation errors.
pub fn ones<B: PrimBackend>(dev: &Device<B>, shape: impl Into<Shape>) -> Result<Tensor<B>> {
    Ok(Tensor::ones(dev, shape, DType::F32)?)
}
