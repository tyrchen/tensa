//! Internal tensor loading and convolution helpers for [`super::campplus::CampPlus`].
#![forbid(unsafe_code)]

use std::collections::HashMap;

use tensa_core::{BackendError, Result};

use super::campplus::CampTensor;

pub(super) fn get_1d<'a>(
    map: &'a HashMap<String, CampTensor>,
    key: &str,
    len: usize,
) -> Result<&'a [f32]> {
    let t = map.get(key).ok_or_else(|| BackendError::InvalidArgs {
        kernel: "CampPlus",
        reason: format!("missing tensor {key}"),
    })?;
    if t.shape != [len] || t.data.len() != len {
        return Err(BackendError::InvalidArgs {
            kernel: "CampPlus",
            reason: format!("tensor {key} expected shape [{len}], got {:?}", t.shape),
        });
    }
    Ok(&t.data)
}

pub(super) fn get_1d_any(
    map: &HashMap<String, CampTensor>,
    keys: &[String],
    len: usize,
) -> Result<Vec<f32>> {
    for k in keys {
        if let Some(t) = map.get(k) {
            if t.shape == [len] && t.data.len() == len {
                return Ok(t.data.clone());
            }
            return Err(BackendError::InvalidArgs {
                kernel: "CampPlus",
                reason: format!("tensor {k} expected shape [{len}], got {:?}", t.shape),
            });
        }
    }
    Err(BackendError::InvalidArgs {
        kernel: "CampPlus",
        reason: format!("missing 1D tensor from {:?}", keys),
    })
}

/// Loads a Conv1d weight and normalizes to PyTorch `[C_out, C_in, K]` layout.
pub(super) fn get_conv1d(
    map: &HashMap<String, CampTensor>,
    keys: &[String],
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<Vec<f32>> {
    for key in keys {
        if let Some(t) = map.get(key) {
            if t.shape == [c_out, c_in, k] {
                return Ok(t.data.clone());
            }
            if t.shape == [c_out, k, c_in] {
                // MLX [O, K, I] -> [O, I, K]
                let mut out = vec![0.0_f32; c_out * c_in * k];
                for o in 0..c_out {
                    for ki in 0..k {
                        for i in 0..c_in {
                            out[(o * c_in + i) * k + ki] = t.data[(o * k + ki) * c_in + i];
                        }
                    }
                }
                return Ok(out);
            }
            if k == 1 && t.shape == [c_out, c_in] {
                return Ok(t.data.clone());
            }
            return Err(BackendError::InvalidArgs {
                kernel: "CampPlus",
                reason: format!(
                    "tensor {key} expected [{c_out},{c_in},{k}] or [{c_out},{k},{c_in}], got {:?}",
                    t.shape
                ),
            });
        }
    }
    Err(BackendError::InvalidArgs {
        kernel: "CampPlus",
        reason: format!("missing Conv1d tensor from {:?}", keys),
    })
}

/// Loads a Conv2d weight and normalizes to PyTorch `[C_out, C_in, KH, KW]` layout.
pub(super) fn get_conv2d(
    map: &HashMap<String, CampTensor>,
    keys: &[String],
    c_out: usize,
    c_in: usize,
    kh: usize,
    kw: usize,
) -> Result<Vec<f32>> {
    for key in keys {
        if let Some(t) = map.get(key) {
            if t.shape == [c_out, c_in, kh, kw] {
                return Ok(t.data.clone());
            }
            if t.shape == [c_out, kh, kw, c_in] {
                // MLX [O, KH, KW, I] -> [O, I, KH, KW]
                let mut out = vec![0.0_f32; c_out * c_in * kh * kw];
                for o in 0..c_out {
                    for r in 0..kh {
                        for c in 0..kw {
                            for i in 0..c_in {
                                out[((o * c_in + i) * kh + r) * kw + c] =
                                    t.data[((o * kh + r) * kw + c) * c_in + i];
                            }
                        }
                    }
                }
                return Ok(out);
            }
            return Err(BackendError::InvalidArgs {
                kernel: "CampPlus",
                reason: format!(
                    "tensor {key} expected [{c_out},{c_in},{kh},{kw}] or \
                     [{c_out},{kh},{kw},{c_in}], got {:?}",
                    t.shape
                ),
            });
        }
    }
    Err(BackendError::InvalidArgs {
        kernel: "CampPlus",
        reason: format!("missing Conv2d tensor from {:?}", keys),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn conv2d_hwc(
    x: &[f32], // [H, W, C_in]
    w: &[f32], // [C_out, C_in, KH, KW]
    h_in: usize,
    w_in: usize,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> Vec<f32> {
    let h_out = (h_in + 2 * pad_h - kh) / stride_h + 1;
    let w_out = (w_in + 2 * pad_w - kw) / stride_w + 1;
    let mut out = vec![0.0_f32; h_out * w_out * c_out];
    for ho in 0..h_out {
        for wo in 0..w_out {
            let dst_base = (ho * w_out + wo) * c_out;
            for oc in 0..c_out {
                let mut acc = 0.0_f32;
                let w_oc = oc * c_in * kh * kw;
                for r in 0..kh {
                    let hi = (ho * stride_h + r).wrapping_sub(pad_h);
                    if hi >= h_in {
                        continue;
                    }
                    for c in 0..kw {
                        let wi = (wo * stride_w + c).wrapping_sub(pad_w);
                        if wi >= w_in {
                            continue;
                        }
                        let x_base = (hi * w_in + wi) * c_in;
                        for ic in 0..c_in {
                            let w_idx = w_oc + (ic * kh + r) * kw + c;
                            acc = x[x_base + ic].mul_add(w[w_idx], acc);
                        }
                    }
                }
                out[dst_base + oc] = acc;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn conv1d_tc(
    x: &[f32], // [T, C_in]
    w: &[f32], // [C_out, C_in, K]
    t_in: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
) -> Vec<f32> {
    let t_out = (t_in + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
    let mut out = vec![0.0_f32; t_out * c_out];
    for to in 0..t_out {
        let dst_base = to * c_out;
        for oc in 0..c_out {
            let mut acc = 0.0_f32;
            let w_oc = oc * c_in * k;
            for ki in 0..k {
                let ti = (to * stride + ki * dilation).wrapping_sub(pad);
                if ti >= t_in {
                    continue;
                }
                let x_base = ti * c_in;
                for ic in 0..c_in {
                    acc = x[x_base + ic].mul_add(w[w_oc + ic * k + ki], acc);
                }
            }
            out[dst_base + oc] = acc;
        }
    }
    out
}

pub(super) fn linear_tc(
    x: &[f32],         // [T, C_in]
    w: &[f32],         // [C_out, C_in]
    b: Option<&[f32]>, // [C_out]
    t: usize,
    c_in: usize,
    c_out: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; t * c_out];
    for ti in 0..t {
        let x_row = &x[ti * c_in..(ti + 1) * c_in];
        let dst = &mut out[ti * c_out..(ti + 1) * c_out];
        for oc in 0..c_out {
            let mut acc = b.map_or(0.0_f32, |bias| bias[oc]);
            let w_row = &w[oc * c_in..(oc + 1) * c_in];
            for (&xv, &wv) in x_row.iter().zip(w_row) {
                acc = xv.mul_add(wv, acc);
            }
            dst[oc] = acc;
        }
    }
    out
}
