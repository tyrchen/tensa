//! Differentiable N-D Convolutions (`Conv1d`/`Conv2d`/`Conv3d`, `ConvTranspose1d`/`2d` with
//! `stride`, `padding`, `dilation`, `groups`), Pooling (`MaxPool`/`AvgPool`/`AdaptiveAvgPool`),
//! and Bilinear `grid_sample_2d` (`clade:DES-497`, M3-PR1).
//!
//! All convolutions lower via im2col/col2im onto hardware-accelerated `Tensor::matmul` (Apple
//! Accelerate AMX / `faer`, Metal tiled GEMM, CUDA `cuBLASLt`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::PrimBackend;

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

pub(crate) fn conv_out_len(
    in_len: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dil: usize,
) -> Result<usize> {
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

/// Pads 1D/2D/3D spatial dimensions to `(D, H, W)` for zero-sync GPU `im2col_3d`/`col2im_3d`.
fn pad_spatial_3d(s: &[usize], default: usize) -> (usize, usize, usize) {
    match s {
        [w] => (default, default, *w),
        [h, w] => (default, *h, *w),
        [d, h, w] => (*d, *h, *w),
        _ => (default, default, default),
    }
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
    if let Some(target) = crate::amp::autocast_compute_dtype()
        && (x.dtype() == DType::F32
            || weight.dtype() == DType::F32
            || bias.is_some_and(|b| b.dtype() == DType::F32))
    {
        let xc = crate::amp::autocast_var(x, target)?;
        let wc = crate::amp::autocast_var(weight, target)?;
        let bc = bias
            .map(|b| crate::amp::autocast_var(b, target))
            .transpose()?;
        return conv_nd_inner(op_name, &xc, &wc, bc.as_ref(), stride, pad, dil, groups);
    }
    conv_nd_inner(op_name, x, weight, bias, stride, pad, dil, groups)
}

#[allow(clippy::too_many_arguments)]
fn conv_nd_inner<B: PrimBackend>(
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
    let _dev = x.device();

    // Fast path 1: non-overlapping PatchEmbed (`groups == 1, pad == 0, dil == 1, stride == k`)
    // via zero-sync reshape/permute + single 2D GEMM (DiT / ViT).
    if nd == 2
        && groups == 1
        && pad[0] == 0
        && pad[1] == 0
        && dil[0] == 1
        && dil[1] == 1
        && stride[0] == k_spatial[0]
        && stride[1] == k_spatial[1]
        && in_spatial[0] == out_spatial[0] * k_spatial[0]
        && in_spatial[1] == out_spatial[1] * k_spatial[1]
    {
        let (oh, ow) = (out_spatial[0], out_spatial[1]);
        let (kh, kw) = (k_spatial[0], k_spatial[1]);
        let patches = x
            .reshape([batch, c_in, oh, kh, ow, kw])?
            .permute(&[0, 2, 4, 1, 3, 5])?
            .reshape([batch * oh * ow, c_in * kh * kw])?;
        let w2d = weight.reshape([c_out, c_in * kh * kw])?;
        let mut y = patches
            .matmul_transposed(&w2d, false, true)?
            .reshape([batch, oh, ow, c_out])?
            .permute(&[0, 3, 1, 2])?;
        if let Some(b) = bias {
            y = y.add(&b.reshape([1, c_out, 1, 1])?)?;
        }
        return Ok(y);
    }

    // Fast path 2: device-native 1D & 2D Conv (`groups == 1`) via zero-sync GPU/CPU `im2col_2d` +
    // single 2D GEMM (forward, dW, and dX all hit hardware 2D GEMM with zero host round-trip).
    if (nd == 1 || nd == 2) && groups == 1 {
        let (h_in, w_in) = if nd == 1 {
            (1, in_spatial[0])
        } else {
            (in_spatial[0], in_spatial[1])
        };
        let (kh, kw) = if nd == 1 {
            (1, k_spatial[0])
        } else {
            (k_spatial[0], k_spatial[1])
        };
        let (h_out, w_out) = if nd == 1 {
            (1, out_spatial[0])
        } else {
            (out_spatial[0], out_spatial[1])
        };
        let (sh, sw) = if nd == 1 {
            (1, stride[0])
        } else {
            (stride[0], stride[1])
        };
        let (ph, pw) = if nd == 1 {
            (0, pad[0])
        } else {
            (pad[0], pad[1])
        };
        let (dh, dw) = if nd == 1 {
            (1, dil[0])
        } else {
            (dil[0], dil[1])
        };

        let x4 = x.data().reshape([batch, c_in, h_in, w_in])?;
        let col_t = x4.im2col_2d(kh, kw, h_out, w_out, sh, sw, ph, pw, dh, dw)?; // [C*K, N*out]
        let w2d = weight.data().reshape([c_out, c_in * k_vol])?;
        let y_cn = w2d.matmul(&col_t)?; // [C_out, N*out_vol]
        let mut out_dims = Vec::with_capacity(nd + 2);
        out_dims.push(batch);
        out_dims.push(c_out);
        out_dims.extend_from_slice(&out_spatial);
        let mut y = y_cn
            .reshape([c_out, batch, out_vol])?
            .permute(&[1, 0, 2])?
            .reshape(out_dims)?;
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
                let g_cn = g_out
                    .data()
                    .reshape([batch, c_out, out_vol])?
                    .permute(&[1, 0, 2])?
                    .reshape([c_out, batch * out_vol])?;
                let gx = if x_req {
                    let d_col = w2d.matmul_transposed(&g_cn, true, false)?;
                    let dx = d_col
                        .col2im_2d(
                            batch, c_in, h_in, w_in, kh, kw, h_out, w_out, sh, sw, ph, pw, dh, dw,
                        )?
                        .reshape(x_dims.clone())?;
                    Some(Variable::constant(dx))
                } else {
                    None
                };
                let gw = if w_req {
                    let dw = g_cn
                        .matmul_transposed(&col_t, false, true)?
                        .reshape(w_dims.clone())?;
                    Some(Variable::constant(dw))
                } else {
                    None
                };
                let mut out_grads = vec![gx, gw];
                if has_bias {
                    let gb = if b_req {
                        Some(Variable::constant(g_cn.sum_dim(1, false)?))
                    } else {
                        None
                    };
                    out_grads.push(gb);
                }
                Ok(out_grads)
            }))
        });
        return Ok(Variable::from_op(y, gnode));
    }

    // Zero-sync GPU general path (3D conv and grouped conv): im2col_3d + hardware batched GEMM
    let in_dhw = pad_spatial_3d(&in_spatial, 1);
    let k_dhw = pad_spatial_3d(&k_spatial, 1);
    let out_dhw = pad_spatial_3d(&out_spatial, 1);
    let s_dhw = pad_spatial_3d(&stride, 1);
    let p_dhw = pad_spatial_3d(&pad, 0);
    let d_dhw = pad_spatial_3d(&dil, 1);

    let x_5d = x
        .data()
        .reshape([batch, c_in, in_dhw.0, in_dhw.1, in_dhw.2])?;
    let col_t = x_5d
        .im2col_3d(in_dhw, k_dhw, out_dhw, s_dhw, p_dhw, d_dhw)?
        .reshape([batch, groups, c_in_per_g * k_vol, out_vol])?;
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
                let d_col = w_4d_saved.matmul_transposed(&g4, true, false)?.reshape([
                    batch,
                    c_in * k_vol,
                    out_vol,
                ])?;
                let dx = d_col
                    .col2im_3d(batch, c_in, in_dhw, k_dhw, out_dhw, s_dhw, p_dhw, d_dhw)?
                    .reshape(x_dims.clone())?;
                Some(Variable::constant(dx))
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

/// Fused 1D convolution (`groups == 1`) + optional Bias + GeLU directly returning `[N, L_out,
/// C_out]` without intermediate `[N, C_out, L_out] <-> [N, L_out, C_out]` transpose copies.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn conv1d_gelu_btc<B: PrimBackend>(
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    cfg: Conv1dConfig,
) -> Result<Variable<B>> {
    if cfg.groups != 1 || x.rank() != 3 || weight.rank() != 3 {
        return conv1d(x, weight, bias, cfg)?.gelu()?.transpose(1, 2);
    }
    let (batch, c_in, l_in) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let (c_out, w_in, k) = (weight.dims()[0], weight.dims()[1], weight.dims()[2]);
    if w_in != c_in {
        return Err(AutogradError::InvalidGrad(format!(
            "conv1d_gelu_btc invalid c_in={c_in} vs weight in={w_in}"
        )));
    }
    let l_out = conv_out_len(l_in, k, cfg.stride, cfg.padding, cfg.dilation)?;
    let x4 = x.data().contiguous()?.reshape([batch, c_in, 1, l_in])?;
    let col_t = x4.im2col_2d(
        1,
        k,
        1,
        l_out,
        1,
        cfg.stride,
        0,
        cfg.padding,
        1,
        cfg.dilation,
    )?;
    let col_bt = col_t.transpose(0, 1)?.contiguous()?;
    let w2d = weight.data().contiguous()?.reshape([c_out, c_in * k])?;
    let (pre2d, act2d) = if let Some(b) = bias {
        col_bt.linear_nt_bias_gelu(&w2d, &b.data().contiguous()?)?
    } else {
        let pre = col_bt.matmul_transposed(&w2d, false, true)?;
        let act = pre.gelu()?;
        (pre, act)
    };
    let out = act2d.reshape([batch, l_out, c_out])?;

    let mut parents = vec![x.clone(), weight.clone()];
    let has_bias = bias.is_some();
    if let Some(b) = bias {
        parents.push(b.clone());
    }
    let needs_grad = is_grad_enabled() && parents.iter().any(Variable::requires_grad);
    let gnode = needs_grad.then(|| {
        let x_req = x.requires_grad();
        let w_req = weight.requires_grad();
        let b_req = bias.is_some_and(Variable::requires_grad);
        let x_dims = x.dims().to_vec();
        let w_dims = weight.dims().to_vec();
        Arc::new(GradNode::new("conv1d_gelu_btc", parents, move |g_out| {
            let g2d = g_out.data().contiguous()?.reshape([batch * l_out, c_out])?;
            let dpre = g2d.gelu_bwd(&pre2d)?;
            let gx = if x_req {
                let d_col_bt = dpre.matmul_transposed(&w2d, false, false)?;
                let d_col = d_col_bt.transpose(0, 1)?.contiguous()?;
                let dx = d_col
                    .col2im_2d(
                        batch,
                        c_in,
                        1,
                        l_in,
                        1,
                        k,
                        1,
                        l_out,
                        1,
                        cfg.stride,
                        0,
                        cfg.padding,
                        1,
                        cfg.dilation,
                    )?
                    .reshape(x_dims.clone())?;
                Some(Variable::constant(dx))
            } else {
                None
            };
            let gw = if w_req {
                Some(Variable::constant(
                    dpre.matmul_transposed(&col_bt, true, false)?
                        .reshape(w_dims.clone())?,
                ))
            } else {
                None
            };
            let mut out_grads = vec![gx, gw];
            if has_bias {
                let gb = if b_req {
                    Some(Variable::constant(dpre.sum_dim(0, false)?))
                } else {
                    None
                };
                out_grads.push(gb);
            }
            Ok(out_grads)
        }))
    });
    Ok(Variable::from_op(out, gnode))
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
    if let Some(target) = crate::amp::autocast_compute_dtype()
        && (x.dtype() == DType::F32
            || weight.dtype() == DType::F32
            || bias.is_some_and(|b| b.dtype() == DType::F32))
    {
        let xc = crate::amp::autocast_var(x, target)?;
        let wc = crate::amp::autocast_var(weight, target)?;
        let bc = bias
            .map(|b| crate::amp::autocast_var(b, target))
            .transpose()?;
        return conv_transpose_nd_inner(
            op_name,
            &xc,
            &wc,
            bc.as_ref(),
            stride,
            pad,
            out_pad,
            dil,
            groups,
        );
    }
    conv_transpose_nd_inner(op_name, x, weight, bias, stride, pad, out_pad, dil, groups)
}

#[allow(clippy::too_many_arguments)]
fn conv_transpose_nd_inner<B: PrimBackend>(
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
    let _dev = x.device();

    // Zero-sync GPU forward: col = W^T @ X -> col2im_3d into out_spatial
    let out_dhw = pad_spatial_3d(&out_spatial, 1);
    let k_dhw = pad_spatial_3d(&k_spatial, 1);
    let in_dhw = pad_spatial_3d(&in_spatial, 1);
    let s_dhw = pad_spatial_3d(&stride, 1);
    let p_dhw = pad_spatial_3d(&pad, 0);
    let d_dhw = pad_spatial_3d(&dil, 1);

    let w_4d = weight
        .data()
        .reshape([1, groups, c_in_per_g, c_out_per_g * k_vol])?;
    let x_4d = x.data().reshape([batch, groups, c_in_per_g, in_vol])?;
    let col =
        w_4d.matmul_transposed(&x_4d, true, false)?
            .reshape([batch, c_out * k_vol, in_vol])?;
    let mut out_dims = Vec::with_capacity(nd + 2);
    out_dims.push(batch);
    out_dims.push(c_out);
    out_dims.extend_from_slice(&out_spatial);
    let mut y = col
        .col2im_3d(batch, c_out, out_dhw, k_dhw, in_dhw, s_dhw, p_dhw, d_dhw)?
        .reshape(out_dims)?;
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
            let g_5d = g_out
                .data()
                .reshape([batch, c_out, out_dhw.0, out_dhw.1, out_dhw.2])?;
            let g_col = g_5d
                .im2col_3d(out_dhw, k_dhw, in_dhw, s_dhw, p_dhw, d_dhw)?
                .reshape([batch, groups, c_out_per_g * k_vol, in_vol])?;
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

pub use crate::pool_grid::{adaptive_avg_pool2d, avg_pool2d, grid_sample_2d, max_pool2d};
