//! Differentiable 2D pooling (`max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d`) and bilinear
//! `grid_sample_2d` (`clade:DES-504`).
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
