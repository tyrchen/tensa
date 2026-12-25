//! Differentiable N-D Convolutions (`Conv1d`/`Conv2d`/`Conv3d`, `ConvTranspose1d`/`2d` with
//! `stride`, `padding`, `dilation`, `groups`), Pooling (`MaxPool`/`AvgPool`/`AdaptiveAvgPool`),
//! and Bilinear `grid_sample_2d` (`clade:DES-497`, M3-PR1).
//!
//! All convolutions lower via im2col/col2im onto hardware-accelerated `Tensor::matmul` (Apple
//! Accelerate AMX / `faer`, Metal tiled GEMM, CUDA `cuBLASLt`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

/// 1D convolution parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv1dConfig {
    /// Output stride.
    pub stride: usize,
    /// Zero padding on both sides.
    pub padding: usize,
    /// Kernel dilation factor (`>= 1`).
    pub dilation: usize,
    /// Number of blocked channel groups (`1` = standard, `c_in` = depthwise).
    pub groups: usize,
}

impl Default for Conv1dConfig {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        }
    }
}

/// 2D convolution parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dConfig {
    /// `(stride_h, stride_w)`.
    pub stride: (usize, usize),
    /// `(pad_h, pad_w)`.
    pub padding: (usize, usize),
    /// `(dilation_h, dilation_w)`.
    pub dilation: (usize, usize),
    /// Number of channel groups.
    pub groups: usize,
}

impl Default for Conv2dConfig {
    fn default() -> Self {
        Self {
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
        }
    }
}

/// 3D convolution parameters (Video VAE / DiT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv3dConfig {
    /// `(stride_d, stride_h, stride_w)`.
    pub stride: (usize, usize, usize),
    /// `(pad_d, pad_h, pad_w)`.
    pub padding: (usize, usize, usize),
    /// `(dilation_d, dilation_h, dilation_w)`.
    pub dilation: (usize, usize, usize),
    /// Number of channel groups.
    pub groups: usize,
}

impl Default for Conv3dConfig {
    fn default() -> Self {
        Self {
            stride: (1, 1, 1),
            padding: (0, 0, 0),
            dilation: (1, 1, 1),
            groups: 1,
        }
    }
}

fn conv_out_len(in_len: usize, k: usize, stride: usize, pad: usize, dil: usize) -> Result<usize> {
    if stride == 0 || dil == 0 || k == 0 {
        return Err(AutogradError::InvalidGrad(
            "conv kernel, stride, and dilation must be > 0".to_owned(),
        ));
    }
    let eff_k = dil * (k - 1) + 1;
    let padded = in_len + 2 * pad;
    if padded < eff_k {
        return Err(AutogradError::InvalidGrad(format!(
            "padded input len {padded} < effective kernel {eff_k}"
        )));
    }
    Ok((padded - eff_k) / stride + 1)
}

/// Generic im2col / col2im backed N-D convolution helper (handles 1D/2D/3D uniformly with full
/// `stride`, `padding`, `dilation`, `groups`, and hardware GEMM).
#[allow(clippy::too_many_arguments)]
fn im2col_nd(
    x: &[f32],
    batch: usize,
    c_in: usize,
    in_spatial: &[usize],
    k_spatial: &[usize],
    out_spatial: &[usize],
    stride: &[usize],
    pad: &[usize],
    dil: &[usize],
) -> Vec<f32> {
    let nd = in_spatial.len();
    let in_vol: usize = in_spatial.iter().product();
    let k_vol: usize = k_spatial.iter().product();
    let out_vol: usize = out_spatial.iter().product();
    let col_rows = c_in * k_vol;
    let mut cols = vec![0.0_f32; batch * col_rows * out_vol];

    let mut in_strides = vec![1_usize; nd];
    for d in (0..nd.saturating_sub(1)).rev() {
        in_strides[d] = in_strides[d + 1] * in_spatial[d + 1];
    }

    let mut out_coords = vec![0_usize; nd];
    let mut k_coords = vec![0_usize; nd];
    for b in 0..batch {
        let x_b = b * c_in * in_vol;
        let c_b = b * col_rows * out_vol;
        for c in 0..c_in {
            let x_bc = x_b + c * in_vol;
            for kf in 0..k_vol {
                let mut rem = kf;
                for d in (0..nd).rev() {
                    k_coords[d] = rem % k_spatial[d];
                    rem /= k_spatial[d];
                }
                let col_row_base = c_b + (c * k_vol + kf) * out_vol;
                for of in 0..out_vol {
                    let mut rem = of;
                    for d in (0..nd).rev() {
                        out_coords[d] = rem % out_spatial[d];
                        rem /= out_spatial[d];
                    }
                    let mut in_off = 0_usize;
                    let mut valid = true;
                    for d in 0..nd {
                        let pos = (out_coords[d] * stride[d] + k_coords[d] * dil[d]) as isize
                            - (pad[d] as isize);
                        if pos < 0 || (pos as usize) >= in_spatial[d] {
                            valid = false;
                            break;
                        }
                        in_off += (pos as usize) * in_strides[d];
                    }
                    if valid {
                        cols[col_row_base + of] = x[x_bc + in_off];
                    }
                }
            }
        }
    }
    cols
}

#[allow(clippy::too_many_arguments)]
fn col2im_nd(
    cols: &[f32],
    batch: usize,
    c_in: usize,
    in_spatial: &[usize],
    k_spatial: &[usize],
    out_spatial: &[usize],
    stride: &[usize],
    pad: &[usize],
    dil: &[usize],
) -> Vec<f32> {
    let nd = in_spatial.len();
    let in_vol: usize = in_spatial.iter().product();
    let k_vol: usize = k_spatial.iter().product();
    let out_vol: usize = out_spatial.iter().product();
    let col_rows = c_in * k_vol;
    let mut dx = vec![0.0_f32; batch * c_in * in_vol];

    let mut in_strides = vec![1_usize; nd];
    for d in (0..nd.saturating_sub(1)).rev() {
        in_strides[d] = in_strides[d + 1] * in_spatial[d + 1];
    }

    let mut out_coords = vec![0_usize; nd];
    let mut k_coords = vec![0_usize; nd];
    for b in 0..batch {
        let x_b = b * c_in * in_vol;
        let c_b = b * col_rows * out_vol;
        for c in 0..c_in {
            let x_bc = x_b + c * in_vol;
            for kf in 0..k_vol {
                let mut rem = kf;
                for d in (0..nd).rev() {
                    k_coords[d] = rem % k_spatial[d];
                    rem /= k_spatial[d];
                }
                let col_row_base = c_b + (c * k_vol + kf) * out_vol;
                for of in 0..out_vol {
                    let mut rem = of;
                    for d in (0..nd).rev() {
                        out_coords[d] = rem % out_spatial[d];
                        rem /= out_spatial[d];
                    }
                    let mut in_off = 0_usize;
                    let mut valid = true;
                    for d in 0..nd {
                        let pos = (out_coords[d] * stride[d] + k_coords[d] * dil[d]) as isize
                            - (pad[d] as isize);
                        if pos < 0 || (pos as usize) >= in_spatial[d] {
                            valid = false;
                            break;
                        }
                        in_off += (pos as usize) * in_strides[d];
                    }
                    if valid {
                        dx[x_bc + in_off] += cols[col_row_base + of];
                    }
                }
            }
        }
    }
    dx
}

#[allow(clippy::too_many_arguments)]
fn conv_nd_impl<B: PrimBackend>(
    op_name: &'static str,
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    stride: Vec<usize>,
    pad: Vec<usize>,
    dil: Vec<usize>,
    groups: usize,
) -> Result<Variable<B>> {
    let nd = stride.len();
    if x.rank() != nd + 2 || weight.rank() != nd + 2 {
        return Err(AutogradError::InvalidGrad(format!(
            "{op_name} expects rank {} for x and weight, got {:?} and {:?}",
            nd + 2,
            x.dims(),
            weight.dims()
        )));
    }
    let batch = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = weight.dims()[0];
    let c_in_per_g = weight.dims()[1];
    if groups == 0
        || !c_in.is_multiple_of(groups)
        || !c_out.is_multiple_of(groups)
        || c_in / groups != c_in_per_g
    {
        return Err(AutogradError::InvalidGrad(format!(
            "{op_name} invalid groups={groups} for c_in={c_in}, c_out={c_out}, w_in={c_in_per_g}"
        )));
    }
    let c_out_per_g = c_out / groups;
    let in_spatial = x.dims()[2..].to_vec();
    let k_spatial = weight.dims()[2..].to_vec();
    let mut out_spatial = Vec::with_capacity(nd);
    for d in 0..nd {
        out_spatial.push(conv_out_len(
            in_spatial[d],
            k_spatial[d],
            stride[d],
            pad[d],
            dil[d],
        )?);
    }
    let k_vol: usize = k_spatial.iter().product();
    let out_vol: usize = out_spatial.iter().product();
    let dev = x.device();

    // Forward via im2col + hardware batched GEMM over (batch, groups)
    let x_host = x.data().to_vec_f32()?;
    let col_vec = im2col_nd(
        &x_host,
        batch,
        c_in,
        &in_spatial,
        &k_spatial,
        &out_spatial,
        &stride,
        &pad,
        &dil,
    );
    let col_t =
        Tensor::from_slice_f32(dev, &col_vec, [batch, groups, c_in_per_g * k_vol, out_vol])?;
    let w_4d = weight
        .data()
        .reshape([1, groups, c_out_per_g, c_in_per_g * k_vol])?;
    let mut y = w_4d.matmul(&col_t)?; // [batch, groups, c_out_per_g, out_vol]
    let mut out_dims = Vec::with_capacity(nd + 2);
    out_dims.push(batch);
    out_dims.push(c_out);
    out_dims.extend_from_slice(&out_spatial);
    y = y.reshape(out_dims)?;

    if let Some(b) = bias {
        let mut b_shape = vec![1_usize; nd + 2];
        b_shape[1] = c_out;
        y = y.add(&b.data().reshape(b_shape)?)?;
    }

    let mut inputs_vec = vec![x.clone(), weight.clone()];
    let has_bias = bias.is_some();
    if let Some(b) = bias {
        inputs_vec.push(b.clone());
    }
    let needs_grad = is_grad_enabled() && inputs_vec.iter().any(Variable::requires_grad);
    let gnode = needs_grad.then(|| {
        let x_req = x.requires_grad();
        let w_req = weight.requires_grad();
        let b_req = bias.is_some_and(Variable::requires_grad);
        let x_dims = x.dims().to_vec();
        let w_dims = weight.dims().to_vec();
        let w_4d_saved = w_4d;
        let col_saved = col_t;
        Arc::new(GradNode::new(op_name, inputs_vec, move |g_out| {
            let g4 = g_out
                .data()
                .reshape([batch, groups, c_out_per_g, out_vol])?;
            let gx = if x_req {
                // d_col = W^T @ dY : [batch, groups, c_in_per_g * k_vol, out_vol]
                let d_col = w_4d_saved.matmul_transposed(&g4, true, false)?;
                let d_col_h = d_col.to_vec_f32()?;
                let dx_h = col2im_nd(
                    &d_col_h,
                    batch,
                    c_in,
                    &in_spatial,
                    &k_spatial,
                    &out_spatial,
                    &stride,
                    &pad,
                    &dil,
                );
                Some(Variable::constant(Tensor::from_slice_f32(
                    g_out.device(),
                    &dx_h,
                    x_dims.clone(),
                )?))
            } else {
                None
            };
            let gw = if w_req {
                // dW = sum_b (dY @ col^T) : [groups, c_out_per_g, c_in_per_g * k_vol]
                let dw_b = g4.matmul_transposed(&col_saved, false, true)?;
                let dw = dw_b.sum_dim(0, false)?.reshape(w_dims.clone())?;
                Some(Variable::constant(dw))
            } else {
                None
            };
            let mut out_grads = vec![gx, gw];
            if has_bias {
                let gb = if b_req {
                    let g_bc = g_out.data().reshape([batch, c_out, out_vol])?;
                    let db = g_bc.sum_dim(2, false)?.sum_dim(0, false)?;
                    Some(Variable::constant(db))
                } else {
                    None
                };
                out_grads.push(gb);
            }
            Ok(out_grads)
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable 1D convolution `[N, C_in, L]` with `[C_out, C_in/G, K]`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn conv1d<B: PrimBackend>(
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    cfg: Conv1dConfig,
) -> Result<Variable<B>> {
    conv_nd_impl(
        "conv1d",
        x,
        weight,
        bias,
        vec![cfg.stride],
        vec![cfg.padding],
        vec![cfg.dilation],
        cfg.groups,
    )
}

/// Differentiable 2D convolution `[N, C_in, H, W]` with `[C_out, C_in/G, K_h, K_w]`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn conv2d<B: PrimBackend>(
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    cfg: Conv2dConfig,
) -> Result<Variable<B>> {
    conv_nd_impl(
        "conv2d",
        x,
        weight,
        bias,
        vec![cfg.stride.0, cfg.stride.1],
        vec![cfg.padding.0, cfg.padding.1],
        vec![cfg.dilation.0, cfg.dilation.1],
        cfg.groups,
    )
}

/// Differentiable 3D convolution `[N, C_in, D, H, W]` with `[C_out, C_in/G, K_d, K_h, K_w]`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn conv3d<B: PrimBackend>(
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    cfg: Conv3dConfig,
) -> Result<Variable<B>> {
    conv_nd_impl(
        "conv3d",
        x,
        weight,
        bias,
        vec![cfg.stride.0, cfg.stride.1, cfg.stride.2],
        vec![cfg.padding.0, cfg.padding.1, cfg.padding.2],
        vec![cfg.dilation.0, cfg.dilation.1, cfg.dilation.2],
        cfg.groups,
    )
}

/// Differentiable transposed convolution helper (exact linear adjoint of `conv_nd`).
///
/// Weight layout matches PyTorch: `[C_in, C_out / groups, K...]`.
#[allow(clippy::too_many_arguments)]
fn conv_transpose_nd_impl<B: PrimBackend>(
    op_name: &'static str,
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    stride: Vec<usize>,
    pad: Vec<usize>,
    out_pad: Vec<usize>,
    dil: Vec<usize>,
    groups: usize,
) -> Result<Variable<B>> {
    let nd = stride.len();
    if x.rank() != nd + 2 || weight.rank() != nd + 2 {
        return Err(AutogradError::InvalidGrad(format!(
            "{op_name} expects rank {} for x and weight",
            nd + 2
        )));
    }
    let batch = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out_per_g = weight.dims()[1];
    let c_out = c_out_per_g * groups;
    if groups == 0 || !c_in.is_multiple_of(groups) || weight.dims()[0] != c_in {
        return Err(AutogradError::InvalidGrad(format!(
            "{op_name} invalid weight/group dims"
        )));
    }
    let c_in_per_g = c_in / groups;
    let in_spatial = x.dims()[2..].to_vec();
    let k_spatial = weight.dims()[2..].to_vec();
    let mut out_spatial = Vec::with_capacity(nd);
    for d in 0..nd {
        let sz = (in_spatial[d] - 1) * stride[d] + dil[d] * (k_spatial[d] - 1) + out_pad[d] + 1;
        if sz <= 2 * pad[d] {
            return Err(AutogradError::InvalidGrad(format!(
                "{op_name} output size underflow on axis {d}"
            )));
        }
        out_spatial.push(sz - 2 * pad[d]);
    }
    let in_vol: usize = in_spatial.iter().product();
    let k_vol: usize = k_spatial.iter().product();
    let out_vol: usize = out_spatial.iter().product();
    let dev = x.device();

    // Forward: col = W^T @ X -> col2im into out_spatial
    let w_4d = weight
        .data()
        .reshape([1, groups, c_in_per_g, c_out_per_g * k_vol])?;
    let x_4d = x.data().reshape([batch, groups, c_in_per_g, in_vol])?;
    let col = w_4d.matmul_transposed(&x_4d, true, false)?; // [batch, groups, c_out_per_g * k_vol, in_vol]
    let col_h = col.to_vec_f32()?;
    let y_h = col2im_nd(
        &col_h,
        batch,
        c_out,
        &out_spatial,
        &k_spatial,
        &in_spatial,
        &stride,
        &pad,
        &dil,
    );
    let mut out_dims = Vec::with_capacity(nd + 2);
    out_dims.push(batch);
    out_dims.push(c_out);
    out_dims.extend_from_slice(&out_spatial);
    let mut y = Tensor::from_slice_f32(dev, &y_h, out_dims)?;
    if let Some(b) = bias {
        let mut b_shape = vec![1_usize; nd + 2];
        b_shape[1] = c_out;
        y = y.add(&b.data().reshape(b_shape)?)?;
    }

    let mut inputs_vec = vec![x.clone(), weight.clone()];
    let has_bias = bias.is_some();
    if let Some(b) = bias {
        inputs_vec.push(b.clone());
    }
    let needs_grad = is_grad_enabled() && inputs_vec.iter().any(Variable::requires_grad);
    let gnode = needs_grad.then(|| {
        let x_req = x.requires_grad();
        let w_req = weight.requires_grad();
        let b_req = bias.is_some_and(Variable::requires_grad);
        let x_dims = x.dims().to_vec();
        let w_dims = weight.dims().to_vec();
        Arc::new(GradNode::new(op_name, inputs_vec, move |g_out| {
            let g_h = g_out.data().to_vec_f32()?;
            // im2col(dY) has shape [batch, groups, c_out_per_g * k_vol, in_vol]
            let g_col_h = im2col_nd(
                &g_h,
                batch,
                c_out,
                &out_spatial,
                &k_spatial,
                &in_spatial,
                &stride,
                &pad,
                &dil,
            );
            let g_col = Tensor::from_slice_f32(
                g_out.device(),
                &g_col_h,
                [batch, groups, c_out_per_g * k_vol, in_vol],
            )?;
            let gx = if x_req {
                // dX = W @ g_col
                let dx = w_4d.matmul(&g_col)?.reshape(x_dims.clone())?;
                Some(Variable::constant(dx))
            } else {
                None
            };
            let gw = if w_req {
                // dW = sum_b (X @ g_col^T)
                let dw = x_4d
                    .matmul_transposed(&g_col, false, true)?
                    .sum_dim(0, false)?
                    .reshape(w_dims.clone())?;
                Some(Variable::constant(dw))
            } else {
                None
            };
            let mut out_grads = vec![gx, gw];
            if has_bias {
                let gb = if b_req {
                    let g_bc = g_out.data().reshape([batch, c_out, out_vol])?;
                    let db = g_bc.sum_dim(2, false)?.sum_dim(0, false)?;
                    Some(Variable::constant(db))
                } else {
                    None
                };
                out_grads.push(gb);
            }
            Ok(out_grads)
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable 1D transposed convolution (Audio Vocoders / WaveNet decoders).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn conv_transpose1d<B: PrimBackend>(
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    cfg: Conv1dConfig,
    output_padding: usize,
) -> Result<Variable<B>> {
    conv_transpose_nd_impl(
        "conv_transpose1d",
        x,
        weight,
        bias,
        vec![cfg.stride],
        vec![cfg.padding],
        vec![output_padding],
        vec![cfg.dilation],
        cfg.groups,
    )
}

/// Differentiable 2D transposed convolution (UNet / VAE / GAN generators).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn conv_transpose2d<B: PrimBackend>(
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    cfg: Conv2dConfig,
    output_padding: (usize, usize),
) -> Result<Variable<B>> {
    conv_transpose_nd_impl(
        "conv_transpose2d",
        x,
        weight,
        bias,
        vec![cfg.stride.0, cfg.stride.1],
        vec![cfg.padding.0, cfg.padding.1],
        vec![output_padding.0, output_padding.1],
        vec![cfg.dilation.0, cfg.dilation.1],
        cfg.groups,
    )
}

// ================================================================================================
// Pooling (MaxPool2d, AvgPool2d, AdaptiveAvgPool2d) & Bilinear grid_sample_2d
// ================================================================================================

/// Differentiable 2D max pooling over `[N, C, H, W]`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn max_pool2d<B: PrimBackend>(
    x: &Variable<B>,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
) -> Result<Variable<B>> {
    if x.rank() != 4 {
        return Err(AutogradError::InvalidGrad(
            "max_pool2d expects 4D [N,C,H,W]".to_owned(),
        ));
    }
    let (n, c, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let oh = conv_out_len(h, kernel.0, stride.0, padding.0, 1)?;
    let ow = conv_out_len(w, kernel.1, stride.1, padding.1, 1)?;
    let src = x.data().to_vec_f32()?;
    let mut out = vec![0.0_f32; n * c * oh * ow];
    let mut argmax_idx = vec![0_usize; n * c * oh * ow];

    for b in 0..n {
        for ch in 0..c {
            let in_base = (b * c + ch) * h * w;
            let out_base = (b * c + ch) * oh * ow;
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut best = f32::NEG_INFINITY;
                    let mut best_i = in_base;
                    for ky in 0..kernel.0 {
                        let iy = (oy * stride.0 + ky) as isize - (padding.0 as isize);
                        if iy < 0 || (iy as usize) >= h {
                            continue;
                        }
                        for kx in 0..kernel.1 {
                            let ix = (ox * stride.1 + kx) as isize - (padding.1 as isize);
                            if ix < 0 || (ix as usize) >= w {
                                continue;
                            }
                            let idx = in_base + (iy as usize) * w + (ix as usize);
                            if src[idx] > best {
                                best = src[idx];
                                best_i = idx;
                            }
                        }
                    }
                    let oidx = out_base + oy * ow + ox;
                    out[oidx] = best;
                    argmax_idx[oidx] = best_i;
                }
            }
        }
    }
    let y = Tensor::from_slice_f32(x.device(), &out, [n, c, oh, ow])?;
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let in_numel = n * c * h * w;
        let in_dims = x.dims().to_vec();
        Arc::new(GradNode::new("max_pool2d", vec![x.clone()], move |g| {
            let gv = g.data().to_vec_f32()?;
            let mut dx = vec![0.0_f32; in_numel];
            for (&src_i, &grad_v) in argmax_idx.iter().zip(&gv) {
                dx[src_i] += grad_v;
            }
            Ok(vec![Some(Variable::constant(Tensor::from_slice_f32(
                g.device(),
                &dx,
                in_dims.clone(),
            )?))])
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable 2D average pooling over `[N, C, H, W]`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn avg_pool2d<B: PrimBackend>(
    x: &Variable<B>,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
) -> Result<Variable<B>> {
    if x.rank() != 4 {
        return Err(AutogradError::InvalidGrad(
            "avg_pool2d expects 4D [N,C,H,W]".to_owned(),
        ));
    }
    let (n, c, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let oh = conv_out_len(h, kernel.0, stride.0, padding.0, 1)?;
    let ow = conv_out_len(w, kernel.1, stride.1, padding.1, 1)?;
    let denom = (kernel.0 * kernel.1) as f32;
    let src = x.data().to_vec_f32()?;
    let mut out = vec![0.0_f32; n * c * oh * ow];
    for b in 0..n {
        for ch in 0..c {
            let in_base = (b * c + ch) * h * w;
            let out_base = (b * c + ch) * oh * ow;
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = 0.0_f32;
                    for ky in 0..kernel.0 {
                        let iy = (oy * stride.0 + ky) as isize - (padding.0 as isize);
                        if iy < 0 || (iy as usize) >= h {
                            continue;
                        }
                        for kx in 0..kernel.1 {
                            let ix = (ox * stride.1 + kx) as isize - (padding.1 as isize);
                            if ix < 0 || (ix as usize) >= w {
                                continue;
                            }
                            sum += src[in_base + (iy as usize) * w + (ix as usize)];
                        }
                    }
                    out[out_base + oy * ow + ox] = sum / denom;
                }
            }
        }
    }
    let y = Tensor::from_slice_f32(x.device(), &out, [n, c, oh, ow])?;
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let in_dims = x.dims().to_vec();
        Arc::new(GradNode::new("avg_pool2d", vec![x.clone()], move |g| {
            let gv = g.data().to_vec_f32()?;
            let mut dx = vec![0.0_f32; n * c * h * w];
            for b in 0..n {
                for ch in 0..c {
                    let in_base = (b * c + ch) * h * w;
                    let out_base = (b * c + ch) * oh * ow;
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let share = gv[out_base + oy * ow + ox] / denom;
                            for ky in 0..kernel.0 {
                                let iy = (oy * stride.0 + ky) as isize - (padding.0 as isize);
                                if iy < 0 || (iy as usize) >= h {
                                    continue;
                                }
                                for kx in 0..kernel.1 {
                                    let ix = (ox * stride.1 + kx) as isize - (padding.1 as isize);
                                    if ix < 0 || (ix as usize) >= w {
                                        continue;
                                    }
                                    dx[in_base + (iy as usize) * w + (ix as usize)] += share;
                                }
                            }
                        }
                    }
                }
            }
            Ok(vec![Some(Variable::constant(Tensor::from_slice_f32(
                g.device(),
                &dx,
                in_dims.clone(),
            )?))])
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable 2D adaptive average pooling (`[N, C, H, W] -> [N, C, out_h, out_w]`).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn adaptive_avg_pool2d<B: PrimBackend>(
    x: &Variable<B>,
    out_size: (usize, usize),
) -> Result<Variable<B>> {
    if x.rank() != 4 || out_size.0 == 0 || out_size.1 == 0 {
        return Err(AutogradError::InvalidGrad(
            "adaptive_avg_pool2d expects 4D [N,C,H,W] and non-zero out_size".to_owned(),
        ));
    }
    let (n, c, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (oh, ow) = out_size;
    let src = x.data().to_vec_f32()?;
    let mut out = vec![0.0_f32; n * c * oh * ow];
    for b in 0..n {
        for ch in 0..c {
            let in_base = (b * c + ch) * h * w;
            let out_base = (b * c + ch) * oh * ow;
            for oy in 0..oh {
                let y0 = (oy * h) / oh;
                let y1 = ((oy + 1) * h).div_ceil(oh);
                for ox in 0..ow {
                    let x0 = (ox * w) / ow;
                    let x1 = ((ox + 1) * w).div_ceil(ow);
                    let mut sum = 0.0_f32;
                    for iy in y0..y1 {
                        for ix in x0..x1 {
                            sum += src[in_base + iy * w + ix];
                        }
                    }
                    out[out_base + oy * ow + ox] = sum / (((y1 - y0) * (x1 - x0)) as f32);
                }
            }
        }
    }
    let y = Tensor::from_slice_f32(x.device(), &out, [n, c, oh, ow])?;
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let in_dims = x.dims().to_vec();
        Arc::new(GradNode::new(
            "adaptive_avg_pool2d",
            vec![x.clone()],
            move |g| {
                let gv = g.data().to_vec_f32()?;
                let mut dx = vec![0.0_f32; n * c * h * w];
                for b in 0..n {
                    for ch in 0..c {
                        let in_base = (b * c + ch) * h * w;
                        let out_base = (b * c + ch) * oh * ow;
                        for oy in 0..oh {
                            let y0 = (oy * h) / oh;
                            let y1 = ((oy + 1) * h).div_ceil(oh);
                            for ox in 0..ow {
                                let x0 = (ox * w) / ow;
                                let x1 = ((ox + 1) * w).div_ceil(ow);
                                let share =
                                    gv[out_base + oy * ow + ox] / (((y1 - y0) * (x1 - x0)) as f32);
                                for iy in y0..y1 {
                                    for ix in x0..x1 {
                                        dx[in_base + iy * w + ix] += share;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(vec![Some(Variable::constant(Tensor::from_slice_f32(
                    g.device(),
                    &dx,
                    in_dims.clone(),
                )?))])
            },
        ))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable bilinear 2D `grid_sample` (`input: [N, C, H, W]`, `grid: [N, H_out, W_out, 2]`
/// in `[-1, 1]`, zero-padding outside bounds) with exact gradients to BOTH `input` and `grid`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn grid_sample_2d<B: PrimBackend>(
    input: &Variable<B>,
    grid: &Variable<B>,
    align_corners: bool,
) -> Result<Variable<B>> {
    if input.rank() != 4
        || grid.rank() != 4
        || grid.dims()[0] != input.dims()[0]
        || grid.dims()[3] != 2
    {
        return Err(AutogradError::InvalidGrad(format!(
            "grid_sample_2d expects input [N,C,H,W] and grid [N,Ho,Wo,2], got {:?} and {:?}",
            input.dims(),
            grid.dims()
        )));
    }
    let (n, c, ih, iw) = (
        input.dims()[0],
        input.dims()[1],
        input.dims()[2],
        input.dims()[3],
    );
    let (oh, ow) = (grid.dims()[1], grid.dims()[2]);
    let inp_h = input.data().to_vec_f32()?;
    let grid_h = grid.data().to_vec_f32()?;

    let unnorm = move |coord: f32, size: usize| -> (f32, f32) {
        if align_corners {
            let mult = 0.5 * ((size.saturating_sub(1)) as f32);
            ((coord + 1.0) * mult, mult)
        } else {
            let mult = 0.5 * (size as f32);
            ((coord + 1.0) * mult - 0.5, mult)
        }
    };

    let mut out = vec![0.0_f32; n * c * oh * ow];
    for b in 0..n {
        for oy in 0..oh {
            for ox in 0..ow {
                let g_off = ((b * oh + oy) * ow + ox) * 2;
                let (ix, _) = unnorm(grid_h[g_off], iw);
                let (iy, _) = unnorm(grid_h[g_off + 1], ih);
                let ix0 = ix.floor() as isize;
                let iy0 = iy.floor() as isize;
                let ix1 = ix0 + 1;
                let iy1 = iy0 + 1;
                let wx1 = ix - (ix0 as f32);
                let wy1 = iy - (iy0 as f32);
                let wx0 = 1.0 - wx1;
                let wy0 = 1.0 - wy1;
                let sample = |ch: usize, y: isize, x: isize| -> f32 {
                    if y >= 0 && (y as usize) < ih && x >= 0 && (x as usize) < iw {
                        inp_h[((b * c + ch) * ih + y as usize) * iw + x as usize]
                    } else {
                        0.0
                    }
                };
                for ch in 0..c {
                    let v = wy0 * wx0 * sample(ch, iy0, ix0)
                        + wy0 * wx1 * sample(ch, iy0, ix1)
                        + wy1 * wx0 * sample(ch, iy1, ix0)
                        + wy1 * wx1 * sample(ch, iy1, ix1);
                    out[((b * c + ch) * oh + oy) * ow + ox] = v;
                }
            }
        }
    }
    let y = Tensor::from_slice_f32(input.device(), &out, [n, c, oh, ow])?;
    let gnode = (is_grad_enabled() && (input.requires_grad() || grid.requires_grad())).then(|| {
        let in_req = input.requires_grad();
        let gr_req = grid.requires_grad();
        let in_dims = input.dims().to_vec();
        let gr_dims = grid.dims().to_vec();
        Arc::new(GradNode::new(
            "grid_sample_2d",
            vec![input.clone(), grid.clone()],
            move |g_out| {
                let gv = g_out.data().to_vec_f32()?;
                let mut d_inp = if in_req {
                    vec![0.0_f32; n * c * ih * iw]
                } else {
                    Vec::new()
                };
                let mut d_grid = if gr_req {
                    vec![0.0_f32; n * oh * ow * 2]
                } else {
                    Vec::new()
                };
                for b in 0..n {
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let g_off = ((b * oh + oy) * ow + ox) * 2;
                            let (ix, d_ix_dgx) = unnorm(grid_h[g_off], iw);
                            let (iy, d_iy_dgy) = unnorm(grid_h[g_off + 1], ih);
                            let ix0 = ix.floor() as isize;
                            let iy0 = iy.floor() as isize;
                            let ix1 = ix0 + 1;
                            let iy1 = iy0 + 1;
                            let wx1 = ix - (ix0 as f32);
                            let wy1 = iy - (iy0 as f32);
                            let wx0 = 1.0 - wx1;
                            let wy0 = 1.0 - wy1;
                            let mut gx_acc = 0.0_f32;
                            let mut gy_acc = 0.0_f32;
                            for ch in 0..c {
                                let go = gv[((b * c + ch) * oh + oy) * ow + ox];
                                let in_base = (b * c + ch) * ih * iw;
                                let mut get_v = |y: isize, x: isize, w_in: f32| -> f32 {
                                    if y >= 0 && (y as usize) < ih && x >= 0 && (x as usize) < iw {
                                        let idx = in_base + (y as usize) * iw + x as usize;
                                        if in_req {
                                            d_inp[idx] += go * w_in;
                                        }
                                        inp_h[idx]
                                    } else {
                                        0.0
                                    }
                                };
                                let v00 = get_v(iy0, ix0, wy0 * wx0);
                                let v01 = get_v(iy0, ix1, wy0 * wx1);
                                let v10 = get_v(iy1, ix0, wy1 * wx0);
                                let v11 = get_v(iy1, ix1, wy1 * wx1);
                                if gr_req {
                                    gx_acc += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10));
                                    gy_acc += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01));
                                }
                            }
                            if gr_req {
                                d_grid[g_off] = gx_acc * d_ix_dgx;
                                d_grid[g_off + 1] = gy_acc * d_iy_dgy;
                            }
                        }
                    }
                }
                let gi = if in_req {
                    Some(Variable::constant(Tensor::from_slice_f32(
                        g_out.device(),
                        &d_inp,
                        in_dims.clone(),
                    )?))
                } else {
                    None
                };
                let gg = if gr_req {
                    Some(Variable::constant(Tensor::from_slice_f32(
                        g_out.device(),
                        &d_grid,
                        gr_dims.clone(),
                    )?))
                } else {
                    None
                };
                Ok(vec![gi, gg])
            },
        ))
    });
    let _ = DType::F32;
    Ok(Variable::from_op(y, gnode))
}
