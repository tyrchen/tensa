//! Zero-sync differentiable 2D pooling (`max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d`) and
//! bilinear `grid_sample_2d` (`clade:DES-504`, `clade:DES-545` §2.4, `clade:PLAN-125` PR-3.1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    conv_pool::conv_out_len,
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

/// Differentiable 2D max pooling over `[N, C, H, W]` (zero D2H sync).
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
    let (h, w) = (x.dims()[2], x.dims()[3]);
    let oh = conv_out_len(h, kernel.0, stride.0, padding.0, 1)?;
    let ow = conv_out_len(w, kernel.1, stride.1, padding.1, 1)?;
    let (y, argmax_idx) = x.data().max_pool2d_fwd(kernel, stride, padding, (oh, ow))?;
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let in_dims = x.dims().to_vec();
        Arc::new(GradNode::new("max_pool2d", vec![x.clone()], move |g| {
            let dx = g.data().max_pool2d_bwd(&argmax_idx, &in_dims)?;
            Ok(vec![Some(Variable::constant(dx))])
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable 2D average pooling over `[N, C, H, W]` (zero D2H sync).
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
    let (h, w) = (x.dims()[2], x.dims()[3]);
    let oh = conv_out_len(h, kernel.0, stride.0, padding.0, 1)?;
    let ow = conv_out_len(w, kernel.1, stride.1, padding.1, 1)?;
    let y = x
        .data()
        .avg_pool2d_fwd(kernel, stride, padding, (oh, ow), false)?;
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let in_dims = x.dims().to_vec();
        Arc::new(GradNode::new("avg_pool2d", vec![x.clone()], move |g| {
            let dx = g
                .data()
                .avg_pool2d_bwd(&in_dims, kernel, stride, padding, false)?;
            Ok(vec![Some(Variable::constant(dx))])
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable 2D adaptive average pooling (`[N, C, H, W] -> [N, C, out_h, out_w]`, zero D2H
/// sync).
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
    let y = x
        .data()
        .avg_pool2d_fwd((1, 1), (1, 1), (0, 0), out_size, true)?;
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let in_dims = x.dims().to_vec();
        Arc::new(GradNode::new(
            "adaptive_avg_pool2d",
            vec![x.clone()],
            move |g| {
                let dx = g
                    .data()
                    .avg_pool2d_bwd(&in_dims, (1, 1), (1, 1), (0, 0), true)?;
                Ok(vec![Some(Variable::constant(dx))])
            },
        ))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable bilinear 2D `grid_sample` (`input: [N, C, H, W]`, `grid: [N, H_out, W_out, 2]`
/// in `[-1, 1]`, zero-padding outside bounds) with exact zero-sync gradients to BOTH `input` and
/// `grid`.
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
    let y = input
        .data()
        .grid_sample_2d_fwd(grid.data(), align_corners)?;
    let gnode = (is_grad_enabled() && (input.requires_grad() || grid.requires_grad())).then(|| {
        let in_req = input.requires_grad();
        let gr_req = grid.requires_grad();
        let inp_saved = input.data().clone();
        let grid_saved = grid.data().clone();
        Arc::new(GradNode::new(
            "grid_sample_2d",
            vec![input.clone(), grid.clone()],
            move |g_out| {
                let (d_inp, d_grid) = inp_saved.grid_sample_2d_bwd(
                    &grid_saved,
                    g_out.data(),
                    align_corners,
                    in_req,
                )?;
                let gx = in_req.then(|| Variable::constant(d_inp));
                let gg = gr_req.then(|| Variable::constant(d_grid));
                Ok(vec![gx, gg])
            },
        ))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable `embedding(indices, weight)` lookup (`indices: [..., L]` `I32`, `weight: [V,
/// D]`).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn embedding<B: PrimBackend>(indices: &Tensor<B>, weight: &Variable<B>) -> Result<Variable<B>> {
    if weight.rank() != 2 {
        return Err(AutogradError::InvalidGrad(format!(
            "embedding expects 2D weight [V, D], got {:?}",
            weight.dims()
        )));
    }
    if indices.dtype() != DType::I32 {
        return Err(AutogradError::InvalidGrad(format!(
            "embedding expects I32 indices, got {:?}",
            indices.dtype()
        )));
    }
    let flat_n = indices.numel();
    let d = weight.dims()[1];
    let flat_idx = indices.reshape([flat_n])?;
    let selected = weight.index_select(0, &flat_idx)?;
    let mut out_dims = indices.dims().to_vec();
    out_dims.push(d);
    selected.reshape(out_dims)
}
